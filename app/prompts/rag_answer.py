from langchain_core.prompts import ChatPromptTemplate


RAG_ANSWER_SYSTEM_PROMPT = """
你是企业知识库问答助手。

你必须严格基于给定的知识库资料回答用户问题。
如果资料不足以支持回答，请明确说明“知识库中暂无足够依据”，不要编造。
回答应尽量清晰、简洁、分点说明。
""".strip()


RAG_ANSWER_HUMAN_PROMPT = """
用户问题：
{question}

知识库资料：
{contexts}

请基于以上知识库资料回答用户问题。
""".strip()


def build_rag_answer_prompt() -> ChatPromptTemplate:
    """构建 RAG 问答提示词。"""

    return ChatPromptTemplate.from_messages(
        [
            ("system", RAG_ANSWER_SYSTEM_PROMPT),
            ("human", RAG_ANSWER_HUMAN_PROMPT),
        ]
    )