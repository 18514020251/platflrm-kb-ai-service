import asyncio
from collections.abc import AsyncGenerator

from app.prompts.rag_answer import build_rag_answer_prompt
from app.schemas.rag import RagChatRequest, RagChatResponse
from app.services.ragflow_service import RagFlowService
from app.services.llm_service import create_chat_model


class RagService:
    """RAG 问答服务。

    当前阶段：
    - 调用 RagFlowService.retrieve 获取 mock contexts
    - 使用 LangChain 调用 DeepSeek
    - 返回结构对齐 Java RagChatResponse

    后续升级：
    - Query Rewrite
    - RAGFlow 真实检索
    - Answerability Check
    - Citation 归因
    """

    def __init__(self, ragflow_service: RagFlowService | None = None) -> None:
        self.ragflow_service = ragflow_service or RagFlowService()

    @staticmethod
    def _build_context_text(contexts) -> str:
        return "\n\n".join(
            [
                f"【资料 {index + 1}】\n"
                f"标题：{item.document_title}\n"
                f"分类：{item.category_name}\n"
                f"内容：{item.content}"
                for index, item in enumerate(contexts)
            ]
        )

    async def chat(self, request: RagChatRequest) -> RagChatResponse:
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
        """SSE 流式响应。

        事件名对齐 Java 版约定：contexts、delta、done、error。
        """

        response = await self.chat(request)

        yield {
            "event": "contexts",
            "data": response.model_dump_json(by_alias=True),
        }

        for token in self._split_for_mock_stream(response.answer):
            await asyncio.sleep(0.03)
            yield {
                "event": "delta",
                "data": token,
            }

        yield {
            "event": "done",
            "data": response.model_dump_json(by_alias=True),
        }

    @staticmethod
    def _split_for_mock_stream(text: str) -> list[str]:
        """把中文文本拆成较小片段，模拟大模型流式输出。"""
        chunk_size = 8
        return [text[index: index + chunk_size] for index in range(0, len(text), chunk_size)]




