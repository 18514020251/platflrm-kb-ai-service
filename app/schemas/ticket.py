from pydantic import BaseModel, ConfigDict, Field


class AssistantTicketVO(BaseModel):
    """对齐 Java AssistantTicketVO。"""

    model_config = ConfigDict(populate_by_name=True)

    ticketId: int | None = None
    ticketNo: str | None = None
    status: str | None = None
    ticketTypeCode: str | None = None
    title: str | None = None


class CreateAiTicketRequest(BaseModel):
    """对齐 Java CreateAiTicketRequest。"""

    model_config = ConfigDict(populate_by_name=True)

    creatorId: int
    creatorName: str
    ticketTypeCode: str = Field(default="GENERAL")
    title: str = Field(..., max_length=128)
    content: str = Field(..., max_length=2000)
    priority: str | None = Field(default="NORMAL")
    sourceRef: str | None = None


class CreateAiTicketResponse(BaseModel):
    """对齐 Java CreateAiTicketResponse。"""

    model_config = ConfigDict(populate_by_name=True)

    ticketId: int | None = None
    ticketNo: str | None = None
    status: str | None = None


class QueryAiTicketRequest(BaseModel):
    """对齐 Java QueryAiTicketRequest。"""

    model_config = ConfigDict(populate_by_name=True)

    creatorId: int | None = None
    assigneeId: int | None = None
    scope: str | None = "CREATED_BY_ME"
    ticketNo: str | None = None
    status: str | None = None
    pageNum: int = 1
    pageSize: int = 5


class QueryAiTicketItem(BaseModel):
    """对齐 Java QueryAiTicketItem。"""

    model_config = ConfigDict(populate_by_name=True)

    ticketId: int | None = None
    ticketNo: str | None = None
    ticketTypeId: int | None = None
    ticketTypeCode: str | None = None
    ticketTypeName: str | None = None
    title: str | None = None
    content: str | None = None
    status: str | None = None
    priority: str | None = None
    source: str | None = None
    sourceRef: str | None = None
    creatorId: int | None = None
    creatorName: str | None = None
    assigneeId: int | None = None
    assigneeName: str | None = None
    closedAt: str | None = None
    statusRemark: str | None = None
    createdAt: str | None = None
    updatedAt: str | None = None


class QueryAiTicketResponse(BaseModel):
    """对齐 Java QueryAiTicketResponse。"""

    model_config = ConfigDict(populate_by_name=True)

    queryType: str | None = None
    total: int = 0
    tickets: list[QueryAiTicketItem] = Field(default_factory=list)
