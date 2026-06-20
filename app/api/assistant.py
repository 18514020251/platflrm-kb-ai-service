from fastapi import APIRouter

from app.core.response import Result
from app.schemas.assistant import AssistantChatRequest, AssistantChatResponse
from app.services.assistant_service import AssistantService

router = APIRouter(prefix="/assistant", tags=["assistant"])
assistant_service = AssistantService()


@router.post("/chat", response_model=Result[AssistantChatResponse])
async def chat(request: AssistantChatRequest) -> Result[AssistantChatResponse]:
    """智能助手统一入口。

    注意：该接口对齐 Java 版，返回 Result<AssistantChatResponse>。
    """
    response = await assistant_service.chat(request)
    return Result.success(response)
