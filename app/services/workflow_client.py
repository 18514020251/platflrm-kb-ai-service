import logging

import httpx

from app.core.config import get_settings
from app.schemas.ticket import (
    CreateAiTicketRequest,
    CreateAiTicketResponse,
    QueryAiTicketRequest,
    QueryAiTicketResponse,
)

logger = logging.getLogger(__name__)


class WorkflowClient:
    """workflow-service 内部接口客户端。

    第一阶段暂未在 Assistant 中真正调用。
    第四阶段做工单 Agent 时会使用这里。
    """

    def __init__(self) -> None:
        settings = get_settings()
        self.base_url = settings.workflow_base_url.rstrip("/")
        self.internal_token = settings.workflow_internal_token

    async def create_ticket(self, request: CreateAiTicketRequest) -> CreateAiTicketResponse:
        url = f"{self.base_url}/internal/ai/tickets"
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(url, json=request.model_dump(), headers=self._headers())
            response.raise_for_status()
            payload = response.json()

        data = payload.get("data") if isinstance(payload, dict) else payload
        return CreateAiTicketResponse.model_validate(data or {})

    async def query_ticket(self, request: QueryAiTicketRequest) -> QueryAiTicketResponse:
        url = f"{self.base_url}/internal/ai/tickets/query"
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.post(url, json=request.model_dump(), headers=self._headers())
            response.raise_for_status()
            payload = response.json()

        data = payload.get("data") if isinstance(payload, dict) else payload
        return QueryAiTicketResponse.model_validate(data or {})

    def _headers(self) -> dict[str, str]:
        return {
            "Content-Type": "application/json",
            "X-Internal-Token": self.internal_token,
        }
