from app.core.config import get_settings

from langchain_openai import ChatOpenAI


DEFAULT_MODEL = "deepseek-chat"
DEFAULT_BASE_URL = "https://api.deepseek.com"


def create_chat_model() -> ChatOpenAI:
    """创建 OpenAI-compatible 聊天模型客户端。"""

    settings = get_settings()

    if not settings.deepseek_api_key:
        raise ValueError("未配置 DEEPSEEK_API_KEY，无法初始化大模型。")

    return ChatOpenAI(
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
        temperature=settings.deepseek_temperature,
    )