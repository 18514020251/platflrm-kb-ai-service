from fastapi import APIRouter
from sse_starlette.sse import EventSourceResponse

from app.schemas.rag import RagChatRequest, RagChatResponse
from app.services.rag_service import RagService


# 当前文件定义 RAG 相关接口
# 全部接口路径以 /rag 开头，Swagger 文档归到 rag 分组
router = APIRouter(prefix="/rag", tags=["rag"])

# 创建 RagService 服务对象
# 注意：这里不是 FastAPI 依赖注入，而是模块加载时手动实例化
rag_service = RagService()


# 注册 POST /rag/chat 接口
# response_model=RagChatResponse：# 1. 告诉 FastAPI 响应结构是 RagChatResponse
# 2. 用于响应数据校验 / 序列化 / Swagger 文档生成
# 3. 可能过滤掉响应模型中未定义的多余字段
@router.post("/chat", response_model=RagChatResponse)
async def chat(request: RagChatRequest) -> RagChatResponse:
    """RAG 知识库问答。

    注意：该接口对齐 Java 版，直接返回 RagChatResponse，不包 Result。
    """
    # await：等待异步方法执行完成
    # rag_service.chat(request) 大概率会调用 RAGFlow / LLM 等外部服务
    # 这些属于 I/O 操作，所以用异步方式处理
    return await rag_service.chat(request)


# 注册 POST /rag/chat/stream 接口
# 用于 RAG 知识库流式问答
# 返回 SSE 流式响应，适合 AI 打字机效果
@router.post("/chat/stream")
async def chat_stream(request: RagChatRequest) -> EventSourceResponse:
    """RAG 知识库流式问答。"""

    # EventSourceResponse：SSE 响应对象
    # rag_service.chat_stream(request) 通常返回一个异步生成器/数据流
    # 这里不 await，因为不是等待最终结果，而是把数据流交给 EventSourceResponse 持续推送
    return EventSourceResponse(rag_service.chat_stream(request))