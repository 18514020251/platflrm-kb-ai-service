from app.core.config import get_settings

from langchain_openai import ChatOpenAI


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

def create_chat_model(streaming: bool = False) -> ChatOpenAI:
    """创建 OpenAI-compatible 聊天模型客户端。

    streaming=True 时用于 SSE 流式输出。
    """

    settings = get_settings()

    if not settings.deepseek_api_key:
        raise ValueError("未配置 DEEPSEEK_API_KEY，无法初始化大模型。")

    return ChatOpenAI(
        model=settings.deepseek_model,
        api_key=settings.deepseek_api_key,
        base_url=settings.deepseek_base_url,
        temperature=settings.deepseek_temperature,
        streaming=streaming,
    )