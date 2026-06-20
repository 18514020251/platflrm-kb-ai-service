from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.schemas.rag import RagChatResponse
from app.schemas.ticket import AssistantTicketVO


class AssistantChatRequest(BaseModel):
    """对齐 Java AssistantChatRequest。

    当前 Java Controller 会从 Sa-Token 获取 creatorId/creatorName，
    但 Python 初版先允许请求体传入，方便本地测试。
    """

    model_config = ConfigDict(populate_by_name=True)

    question: str = Field(..., min_length=1, max_length=500)
    topK: int | None = Field(default=5, ge=1, le=10)
    categoryId: int | None = None
    creatorId: int | None = None
    creatorName: str | None = None
    autoCreateTicket: bool | None = True

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("问题不能为空")
        return normalized

    def safe_top_k(self) -> int:
        if self.topK is None or self.topK < 1:
            return 5
        return min(self.topK, 10)

    def auto_create_ticket_or_true(self) -> bool:
        return self.autoCreateTicket is None or self.autoCreateTicket


class AssistantChatResponse(BaseModel):
    """对齐 Java AssistantChatResponse。"""

    model_config = ConfigDict(populate_by_name=True)

    intent: str
    answer: str
    toolExecuted: bool = False
    toolName: str | None = None
    ticket: AssistantTicketVO | None = None
    rag: RagChatResponse | None = None
