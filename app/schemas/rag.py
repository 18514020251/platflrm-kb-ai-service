from pydantic import BaseModel, ConfigDict, Field, field_validator

from enum import StrEnum


def to_camel(value: str) -> str:
    """将 snake_case 转为 camelCase。

    示例：
    top_k -> topK
    category_id -> categoryId
    execution_log_id -> executionLogId
    """
    parts = value.split("_")
    return parts[0] + "".join(part.capitalize() for part in parts[1:])


class ApiModel(BaseModel):
    """API 模型基类。

    统一处理 Python 内部 snake_case 与 Java/前端 camelCase 的转换。

    Python 内部使用：
        request.top_k
        request.category_id

    JSON 对外兼容：
        topK
        categoryId
    """

    model_config = ConfigDict(
        populate_by_name=True,
        alias_generator=to_camel,  # 指定别名生成函数器
    )


class RagChatRequest(ApiModel):
    """对齐 Java RagChatRequest。

    Java 字段：
    - question
    - topK
    - categoryId
    - executionLogId

    Python 内部字段：
    - question
    - top_k
    - category_id
    - execution_log_id
    """

    question: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="用户问题",
    )

    top_k: int | None = Field(
        default=5,
        ge=1,
        le=10,
        description="召回数量",
    )

    category_id: int | None = Field(
        default=None,
        description="分类ID",
    )

    execution_log_id: int | None = Field(
        default=None,
        description="执行日志ID",
    )

    @field_validator("question")
    def question_must_not_be_blank(cls, value: str) -> str:
        """校验 question 不能是空白字符串。

        Field(min_length=1) 只能限制长度至少为 1。
        但如果用户传 "   "，长度也大于 1。
        所以这里手动 strip 后再判断。
        """
        normalized = value.strip()
        if not normalized:
            raise ValueError("问题不能为空")
        return normalized

    def safe_top_k(self) -> int:
        """返回安全的 top_k 值。

        虽然 Field 已经限制了 ge=1, le=10，
        但这里再做一层保护，避免 None 或异常值影响后续逻辑。
        """
        value = self.top_k if self.top_k is not None else 5
        return max(1, min(value, 10))


class RagCitation(ApiModel):
    """对齐 Java RagCitation。

    Java JSON 字段：
    - chunkId
    - documentId
    - documentTitle
    - chunkNo
    - categoryName
    - contentPreview
    - score
    - matchType

    Python 内部字段：
    - chunk_id
    - document_id
    - document_title
    - chunk_no
    - category_name
    - content_preview
    - score
    - match_type
    """

    chunk_id: int | None = None
    document_id: int | None = None
    document_title: str | None = None
    chunk_no: int | None = None
    category_name: str | None = None
    content_preview: str = ""
    score: float | None = None
    match_type: str | None = None


class RagChatResponse(ApiModel):
    """对齐 Java RagChatResponse。

    Java JSON 字段：
    - answer
    - citations
    - rejected
    - rejectReason

    Python 内部字段：
    - answer
    - citations
    - rejected
    - reject_reason
    """

    answer: str
    citations: list[RagCitation] = Field(default_factory=list)
    rejected: bool = False
    reject_reason: str | None = None


class RetrievalMode(StrEnum):
    """对齐 Java RetrievalMode。"""

    KEYWORD = "KEYWORD"
    VECTOR = "VECTOR"
    HYBRID_RRF = "HYBRID_RRF"
    ENHANCED_RRF = "ENHANCED_RRF"


class KnowledgeRagContextRequest(ApiModel):
    """对齐 Java KnowledgeRagContextRequest。

    Java 字段：
    - question
    - topK
    - categoryId
    - retrievalMode
    """

    question: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="用户问题",
    )

    top_k: int | None = Field(
        default=5,
        ge=1,
        le=20,
        description="召回数量",
    )

    category_id: int | None = Field(
        default=None,
        description="分类ID",
    )

    retrieval_mode: RetrievalMode | None = Field(
        default=RetrievalMode.HYBRID_RRF,
        description="检索模式",
    )

    @field_validator("question")
    def question_must_not_be_blank(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("问题不能为空")
        return normalized

    def safe_top_k(self) -> int:
        value = self.top_k if self.top_k is not None else 5
        return max(1, min(value, 20))


class RetrievedContext(ApiModel):
    """Python 内部使用的召回片段模型。

    第一阶段先用于 mock。
    后续 RagFlow 返回结果会适配成这个结构。

    虽然它是内部模型，但仍继承 ApiModel：
    - 内部代码可以用 snake_case
    - 如果外部返回 camelCase，也能兼容解析
    """

    chunk_id: int | None = None
    document_id: int | None = None
    chunk_no: int | None = None
    document_title: str | None = None
    category_name: str | None = None
    content: str
    final_score: float | None = None
    match_type: str | None = None

    def to_citation(self) -> RagCitation:
        """将召回片段转换成对外返回的引用信息。"""

        preview = self.content.strip().replace("\n", " ")

        if len(preview) > 160:
            preview = preview[:160] + "..."

        return RagCitation(
            chunk_id=self.chunk_id,
            document_id=self.document_id,
            document_title=self.document_title,
            chunk_no=self.chunk_no,
            category_name=self.category_name,
            content_preview=preview,
            score=self.final_score,
            match_type=self.match_type,
        )
