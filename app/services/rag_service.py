import asyncio
import os
from collections.abc import AsyncGenerator

from langchain_core.prompts import ChatPromptTemplate

from app.schemas.rag import RagChatRequest, RagChatResponse
from app.services.ragflow_service import RagFlowService
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage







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

    async def chat(self, request: RagChatRequest) -> RagChatResponse:
        contexts = await self.ragflow_service.retrieve(
            question=request.question,
            top_k=request.safe_top_k(),
            category_id=request.category_id,
        )

        citations = [item.to_citation() for item in contexts]

        if not contexts:
            return RagChatResponse(
                answer="知识库中暂未找到足够依据，当前不能可靠回答这个问题。",
                citations=[],
                rejected=True,
                reject_reason="NO_CONTEXT",
            )

        context_text = "\n\n".join(
            [
                f"【资料 {index + 1}】\n"
                f"标题：{item.document_title}\n"
                f"分类：{item.category_name}\n"
                f"内容：{item.content}"
                for index, item in enumerate(contexts)
            ]
        )

        api_key = os.getenv("DEEPSEEK_API_KEY")
        llm_model = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
        base_url = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")

        if not api_key:
            return RagChatResponse(
                answer="当前未配置 DEEPSEEK_API_KEY，无法调用真实大模型。",
                citations=citations,
                rejected=True,
                reject_reason="LLM_CONFIG_MISSING",
            )

        llm = ChatOpenAI(
            model=llm_model,
            api_key=api_key,
            base_url=base_url,
            temperature=0.3,
        )

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "你是企业知识库问答助手。"
                    "你必须基于给定的知识库资料回答问题。"
                    "如果资料不足以回答，请明确说明不能可靠回答，不要编造。",
                ),
                (
                    "human",
                    "用户问题：{question}\n\n"
                    "知识库资料：\n{contexts}\n\n"
                    "请基于以上资料回答用户问题。",
                ),
            ]
        )

        chain = prompt | llm

        result = await chain.ainvoke(
            {
                "question": request.question,
                "contexts": context_text,
            }
        )

        return RagChatResponse(
            answer=str(result.content),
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
        return [text[index : index + chunk_size] for index in range(0, len(text), chunk_size)]