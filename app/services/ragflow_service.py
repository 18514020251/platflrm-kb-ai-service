from app.schemas.rag import RetrievedContext


class RagFlowService:
    """RAGFlow 适配层。

    第一阶段不直接接 RAGFlow，先返回 mock 数据。
    第二阶段会把 retrieve 方法替换成真实 RAGFlow SDK / HTTP API 调用。
    """

    async def retrieve(
        self,
        question: str,
        top_k: int = 5,
        category_id: int | None = None,
        dataset_ids: list[str] | None = None,
    ) -> list[RetrievedContext]:
        _ = category_id
        _ = dataset_ids

        return [
            RetrievedContext(
                chunkId=10001,
                documentId=20001,
                chunkNo=1,
                documentTitle="Python AI 服务接入说明（示例）",
                categoryName="系统说明",
                content=(
                    "这是第一阶段的 mock 知识片段。当前服务已经完成 FastAPI 接口骨架、"
                    "RAG DTO、Assistant DTO 和 SSE 流式响应。后续会将这里替换成 RAGFlow 检索结果。"
                ),
                finalScore=0.99,
                matchType="MOCK",
            ),
            RetrievedContext(
                chunkId=10002,
                documentId=20001,
                chunkNo=2,
                documentTitle="Python AI 服务接入说明（示例）",
                categoryName="系统说明",
                content=f"用户问题是：{question}。第一阶段不会调用真实大模型，只验证链路是否跑通。",
                finalScore=0.88,
                matchType="MOCK",
            ),
        ][:top_k]
