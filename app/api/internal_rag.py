from fastapi import APIRouter

from app.schemas.rag import KnowledgeRagContextRequest, RetrievedContext
from app.services.ragflow_service import RagFlowService


router = APIRouter(prefix="/internal/rag", tags=["internal-rag"])

ragflow_service = RagFlowService()


@router.post("/contexts", response_model=list[RetrievedContext])
async def retrieve_contexts(
    request: KnowledgeRagContextRequest,
) -> list[RetrievedContext]:
    """RAG 知识上下文内部召回接口。

    对齐 Java 旧版：
    POST /internal/rag/contexts

    注意：
    - 直接返回列表
    - 不包装 Result
    - 当前 retrievalMode 先接收但不做不同策略分流
    """

    return await ragflow_service.retrieve(
        question=request.question,
        top_k=request.safe_top_k(),
        category_id=request.category_id,
    )