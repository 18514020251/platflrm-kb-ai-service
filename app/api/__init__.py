from fastapi import APIRouter

# 导入 api 目录下的各个接口模块
# 每个模块里通常都会定义一个 router 对象
from app.api import assistant, health, internal_rag, rag


# 创建总路由对象
# APIRouter 可以理解成一个接口路由集合
# main.py 中会通过 app.include_router(api_router) 把它注册到 FastAPI 应用上
api_router = APIRouter()

# 注册健康检查模块的路由
# health.router 来自 app/api/health.py
api_router.include_router(health.router)

# 注册 RAG 知识库问答模块的路由
# rag.router 来自 app/api/rag.py
api_router.include_router(rag.router)

# 注册智能助手模块的路由
# assistant.router 来自 app/api/assistant.py
api_router.include_router(assistant.router)

# 注册内部 RAG 模块的路由
# internal_rag.router 来自 app/api/internal_rag.py
api_router.include_router(internal_rag.router)