import json
from collections.abc import AsyncGenerator
from typing import Any

from app.prompts.rag_answer import build_rag_answer_prompt
from app.schemas.rag import RagChatRequest, RagChatResponse
from app.services.llm_service import create_chat_model
from app.services.ragflow_service import RagFlowService


class RagService:
    """RAG 问答服务。

    当前能力：
    - 调用 RAGFlowService.retrieve 获取真实 / mock contexts
    - 使用 LangChain 调用 DeepSeek
    - 支持普通问答 / SSE 真流式问答
    - 返回结构对齐 Java RagChatResponse

    后续升级：
    - Query Rewrite
    - Answerability Check
    - Citation 归因增强
    - RAG Trace
    """

    def __init__(self, ragflow_service: RagFlowService | None = None) -> None:
        self.ragflow_service = ragflow_service or RagFlowService()

    async def chat(self, request: RagChatRequest) -> RagChatResponse:
        """普通非流式 RAG 问答。"""

        try:
            contexts = await self.ragflow_service.retrieve(
                question=request.question,
                top_k=request.safe_top_k(),
                category_id=request.category_id,
            )
        except Exception as exc:
            return RagChatResponse(
                answer=f"知识库检索失败：{type(exc).__name__}: {exc}",
                citations=[],
                rejected=True,
                reject_reason="RETRIEVAL_FAILED",
            )

        citations = [item.to_citation() for item in contexts]

        if not contexts:
            return RagChatResponse(
                answer="知识库中暂未找到足够依据，当前不能可靠回答这个问题。",
                citations=[],
                rejected=True,
                reject_reason="NO_CONTEXT",
            )

        context_text = self._build_context_text(contexts)

        llm = create_chat_model()
        prompt = build_rag_answer_prompt()
        chain = prompt | llm

        try:
            result = await chain.ainvoke(
                {
                    "question": request.question,
                    "contexts": context_text,
                }
            )
            answer = str(result.content)

        except Exception as exc:
            return RagChatResponse(
                answer=f"调用大模型失败：{type(exc).__name__}: {exc}",
                citations=citations,
                rejected=True,
                reject_reason="LLM_CALL_FAILED",
            )

        return RagChatResponse(
            answer=answer,
            citations=citations,
            rejected=False,
            reject_reason=None,
        )

    async def chat_stream(self, request: RagChatRequest) -> AsyncGenerator[dict, None]:
        """SSE 真流式 RAG 问答。

        事件约定：
        - contexts：先返回检索到的引用上下文
        - delta：逐段返回模型生成内容
        - done：返回完整 RagChatResponse
        - error：返回错误信息
        """

        try:
            contexts = await self.ragflow_service.retrieve(
                question=request.question,
                top_k=request.safe_top_k(),
                category_id=request.category_id,
            )
        except Exception as exc:
            yield self._sse_event(
                event="error",
                data={
                    "message": f"知识库检索失败：{type(exc).__name__}: {exc}",
                    "reason": "RETRIEVAL_FAILED",
                },
            )
            return

        citations = [item.to_citation() for item in contexts]

        if not contexts:
            response = RagChatResponse(
                answer="知识库中暂未找到足够依据，当前不能可靠回答这个问题。",
                citations=[],
                rejected=True,
                reject_reason="NO_CONTEXT",
            )

            yield {
                "event": "contexts",
                "data": response.model_dump_json(by_alias=True),
            }

            yield {
                "event": "done",
                "data": response.model_dump_json(by_alias=True),
            }

            return

        # 先把 contexts 推给前端。
        # answer 先为空，因为答案还没开始生成。
        context_response = RagChatResponse(
            answer="",
            citations=citations,
            rejected=False,
            reject_reason=None,
        )

        yield {
            "event": "contexts",
            "data": context_response.model_dump_json(by_alias=True),
        }

        context_text = self._build_context_text(contexts)

        llm = create_chat_model(streaming=True)
        prompt = build_rag_answer_prompt()
        chain = prompt | llm

        answer_parts: list[str] = []

        try:
            async for chunk in chain.astream(
                {
                    "question": request.question,
                    "contexts": context_text,
                }
            ):
                token = self._extract_stream_content(chunk)

                if not token:
                    continue

                answer_parts.append(token)

                yield {
                    "event": "delta",
                    "data": token,
                }

        except Exception as exc:
            yield self._sse_event(
                event="error",
                data={
                    "message": f"调用大模型失败：{type(exc).__name__}: {exc}",
                    "reason": "LLM_CALL_FAILED",
                },
            )
            return

        answer = "".join(answer_parts)

        response = RagChatResponse(
            answer=answer,
            citations=citations,
            rejected=False,
            reject_reason=None,
        )

        yield {
            "event": "done",
            "data": response.model_dump_json(by_alias=True),
        }

    @staticmethod
    def _build_context_text(contexts) -> str:
        """把 RAGFlow 返回的 contexts 拼接成 prompt 上下文文本。"""

        return "\n\n".join(
            [
                f"【资料 {index + 1}】\n"
                f"标题：{item.document_title}\n"
                f"分类：{item.category_name}\n"
                f"内容：{item.content}"
                for index, item in enumerate(contexts)
            ]
        )

    @staticmethod
    def _extract_stream_content(chunk: Any) -> str:
        """从 LangChain 流式 chunk 中提取文本。

        ChatOpenAI 流式返回通常是 AIMessageChunk，文本在 chunk.content。
        这里做兼容处理，避免不同模型供应商返回格式略有差异时直接报错。
        """

        content = getattr(chunk, "content", chunk)

        if content is None:
            return ""

        if isinstance(content, str):
            return content

        if isinstance(content, list):
            parts: list[str] = []

            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    parts.append(
                        str(
                            item.get("text")
                            or item.get("content")
                            or ""
                        )
                    )

            return "".join(parts)

        return str(content)

    @staticmethod
    def _sse_event(event: str, data: dict) -> dict:
        """构造 SSE 事件。"""

        return {
            "event": event,
            "data": json.dumps(data, ensure_ascii=False),
        }