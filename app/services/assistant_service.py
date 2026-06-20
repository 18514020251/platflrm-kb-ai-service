from app.schemas.assistant import AssistantChatRequest, AssistantChatResponse
from app.schemas.rag import RagChatRequest
from app.services.rag_service import RagService


class AssistantService:
    """智能助手服务。

    第一阶段只做最简单的受控分发：所有问题都走知识库问答。
    后续会加入：
    - 意图识别：KNOWLEDGE_QA / TICKET_CREATE / TICKET_QUERY
    - 结构化参数抽取
    - 调用 workflow-service 创建/查询工单
    - 知识缺口自动建单
    """

    def __init__(self, rag_service: RagService | None = None) -> None:
        self.rag_service = rag_service or RagService()

    async def chat(self, request: AssistantChatRequest) -> AssistantChatResponse:
        rag_request = RagChatRequest(
            question=request.question,
            topK=request.safe_top_k(),
            categoryId=request.categoryId,
            executionLogId=None,
        )
        rag_response = await self.rag_service.chat(rag_request)

        return AssistantChatResponse(
            intent="KNOWLEDGE_QA",
            answer=rag_response.answer,
            toolExecuted=False,
            toolName=None,
            ticket=None,
            rag=rag_response,
        )
