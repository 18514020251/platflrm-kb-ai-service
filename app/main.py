from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import api_router
from app.core.config import get_settings
from app.core.exceptions import register_exception_handlers
from app.core.logging import configure_logging


# asynccontextmanager 在应用启动时自动进入，退出时自动关闭(生命周期)
@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings() # 获取配置
    configure_logging(settings.log_level) # 配置日志
    yield
    # 后续添加关闭数据库资源


def create_app() -> FastAPI:
    settings = get_settings()  # 获取配置对象

    app = FastAPI(
        title=settings.app_name,
        # todo：这里目前的版本号是写死的，后续可以从settings中获取
        version="0.1.0",
        # 设置 API 文档描述
        description="Python 知识库 / AI 服务。RAGFlow 用于知识库。LangChain 用于 AI 编排。",
        # 应用启动和关闭时，使用 lifespan 函数处理生命周期逻辑。
        lifespan=lifespan,
    )

    # 添加 CORSMiddleware 中间件，允许跨域请求
    app.add_middleware(
        # 中间件类
        CORSMiddleware,
        # 允许哪些前端地址跨域访问
        # settings.cors_origin_list 会把 CORS_ORIGINS 字符串转换成列表
        # 例如 "http://localhost:5173,http://localhost:3000"
        # 转成 ["http://localhost:5173", "http://localhost:3000"]
        allow_origins=settings.cors_origin_list,
        # 是否允许跨域请求携带认证信息
        # 例如 Cookie、Authorization 请求头
        allow_credentials=True,
        # 允许的 HTTP 方法
        allow_methods=["*"],
        # 允许的 HTTP 请求头
        allow_headers=["*"],
    )

    # 注册全局异常处理器
    register_exception_handlers(app)
    # 注册路由
    app.include_router(api_router)

    return app


app = create_app()
