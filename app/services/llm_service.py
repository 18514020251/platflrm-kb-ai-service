import os

from langchain_openai import ChatOpenAI


DEFAULT_MODEL = "deepseek-chat"
DEFAULT_BASE_URL = "https://api.deepseek.com"


def create_chat_model() -> ChatOpenAI:
    """创建 OpenAI-compatible 聊天模型客户端。

    当前默认使用 DeepSeek。
    后续如果要切换 Qwen、OpenAI、硅基流动等兼容接口，
    只需要改环境变量，不需要改 RAG 业务代码。
    """

    api_key = os.getenv("DEEPSEEK_API_KEY")
    model = os.getenv("DEEPSEEK_MODEL", DEFAULT_MODEL)
    base_url = os.getenv("DEEPSEEK_BASE_URL", DEFAULT_BASE_URL)

    if not api_key:
        raise ValueError("未配置 DEEPSEEK_API_KEY，无法初始化大模型。")

    return ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0.3,
    )