from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# (BaseSettings) 表示继承BaseSettings
# Settings 继承了 BaseSettings 的所有属性和方法
# 继承 BaseSettings 后，Settings 具备从环境变量读取配置的能力
# 配合 model_config 里的 env_file=".env"，也可以从 .env 文件读取配置
class Settings(BaseSettings):
    """应用配置。

    说明：
    - 默认从环境变量读取。
    - 本地开发时可以复制 .env.example 为 .env。
    """

    # model_config：配置 Settings 类的读取规则
    # SettingsConfigDict：Pydantic Settings 使用的配置字典类型
    model_config = SettingsConfigDict(
        env_file=".env",  # 从 .env 文件读取环境变量
        env_file_encoding="utf-8",  # 文件编码
        case_sensitive=False,  # 环境变量名不区分大小写
        extra="ignore",  # 忽略未定义的额外字段
    )

    # Field : 字段配置函数
    # 基本语法 -> 字段名: 类型 = Field(参数1=值1, 参数2=值2, ...)
    # default : 默认值 , alias : 外部配置名，也就是环境变量名
    app_name: str = Field(default="platform-kb-ai-service", alias="APP_NAME")
    # Literal : 类型约束 , 如果不是 Literal 的类型，创建 Settings() 对象时会触发校验错误。
    app_env: Literal["local", "dev", "test", "prod"] = Field(default="local", alias="APP_ENV")
    app_host: str = Field(default="0.0.0.0", alias="APP_HOST")
    app_port: int = Field(default=18080, alias="APP_PORT")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")

    cors_origins: str = Field(default="*", alias="CORS_ORIGINS")

    workflow_base_url: str = Field(default="http://localhost:8084", alias="WORKFLOW_BASE_URL")
    workflow_internal_token: str = Field(default="dev-internal-token", alias="WORKFLOW_INTERNAL_TOKEN")

    ragflow_enabled: bool = Field(default=False, alias="RAGFLOW_ENABLED")
    ragflow_base_url: str = Field(default="http://localhost:9380", alias="RAGFLOW_BASE_URL")
    ragflow_api_key: str | None = Field(default=None, alias="RAGFLOW_API_KEY")
    ragflow_dataset_ids: str | None = Field(default=None, alias="RAGFLOW_DATASET_IDS")

    ragflow_page_size: int = Field(default=5, alias="RAGFLOW_PAGE_SIZE")
    ragflow_similarity_threshold: float = Field(default=0.2, alias="RAGFLOW_SIMILARITY_THRESHOLD")
    ragflow_vector_similarity_weight: float = Field(default=0.3, alias="RAGFLOW_VECTOR_SIMILARITY_WEIGHT")
    ragflow_top_k: int = Field(default=1024, alias="RAGFLOW_TOP_K")
    ragflow_keyword: bool = Field(default=True, alias="RAGFLOW_KEYWORD")
    ragflow_highlight: bool = Field(default=False, alias="RAGFLOW_HIGHLIGHT")

    deepseek_api_key: str | None = Field(default=None, alias="DEEPSEEK_API_KEY")
    deepseek_model: str = Field(default="deepseek-chat", alias="DEEPSEEK_MODEL")
    deepseek_base_url: str = Field(default="https://api.deepseek.com", alias="DEEPSEEK_BASE_URL")
    deepseek_temperature: float = Field(default=0.3, alias="DEEPSEEK_TEMPERATURE")

    llm_provider: str = Field(default="mock", alias="LLM_PROVIDER")
    llm_model: str = Field(default="mock-chat", alias="LLM_MODEL")
    openai_api_key: str | None = Field(default=None, alias="OPENAI_API_KEY")
    openai_base_url: str | None = Field(default=None, alias="OPENAI_BASE_URL")

    # @property：把方法变成只读属性，调用时不需要加括号
    @property
    def cors_origin_list(self) -> list[str]:
        # .cors_origins : 获取原始字符串配置
        # .strip() : 去除字符串首尾的空格
        if self.cors_origins.strip() == "*":
            return ["*"]

        # Step 1: self.cors_origins.split(",") -> 分割字符串
        # Step 2: for item in self.cors_origins.split(",") -> 遍历每一项
        # Step 3: if item.strip() -> 过滤空字符串
        # Step 4: item.strip() -> 去除空格
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    @property
    def default_ragflow_dataset_id_list(self) -> list[str]:
        # 检查是否为空
        if not self.ragflow_dataset_ids:
            return []

        # 解析逗号分隔的列表
        return [item.strip() for item in self.ragflow_dataset_ids.split(",") if item.strip()]


# lru_cache : 把函数的返回结果缓存起来。
@lru_cache
def get_settings() -> Settings:
    return Settings()
