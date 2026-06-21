import re
from typing import Any
import hashlib

import httpx

from app.core.config import get_settings
from app.schemas.rag import RetrievedContext


class RagFlowService:
    """RAGFlow 知识库检索适配层。

    目标：
    - 对上层 RagService 隐藏 RAGFlow API 细节
    - 对齐 Java 旧版 KnowledgeRagContextItem 字段
    - 支持 mock / real RAGFlow 一键切换
    """

    async def retrieve(
        self,
        question: str,
        top_k: int,
        category_id: int | None = None,
    ) -> list[RetrievedContext]:
        """
        主入口方法：执行知识库检索。

        Args:
            question: 用户查询问题
            top_k: 返回的最大结果数量
            category_id: 可选的知识分类 ID（当前版本预留，未实际使用）

        Returns:
            检索到的上下文列表，每个元素为 RetrievedContext 对象
        """
        # 获取应用配置实例
        settings = get_settings()

        # 如果禁用了 RAGFlow，则返回 mock 数据
        if not settings.ragflow_enabled:
            return self._mock_retrieve(
                question=question,
                top_k=top_k,
                category_id=category_id,
            )

        # 没有禁用则调用 RAGFlow 真实检索接口
        return await self._retrieve_from_ragflow(
            question=question,
            top_k=top_k,
            category_id=category_id,
        )

    async def _retrieve_from_ragflow(
        self,
        question: str,
        top_k: int,
        category_id: int | None = None,
    ) -> list[RetrievedContext]:
        """
        调用 RAGFlow API 执行真实检索。

        Args:
            question: 用户查询问题
            top_k: 返回的最大结果数量
            category_id: 可选的知识分类 ID（当前版本预留，未实际使用）

        Returns:
            检索到的上下文列表

        Raises:
            ValueError: 当 API Key 或数据集 ID 未配置时
            RuntimeError: 当 RAGFlow API 返回错误时
        """
        # 获取应用配置实例
        settings = get_settings()

        # 校验 API Key 是否配置
        if not settings.ragflow_api_key:
            raise ValueError("未配置 RAGFLOW_API_KEY，无法调用 RAGFlow。")

        # 解析逗号分隔的数据集 ID 列表
        dataset_ids = self._parse_dataset_ids(settings.ragflow_dataset_ids)

        # 校验数据集 ID 是否为空
        if not dataset_ids:
            raise ValueError("未配置 RAGFLOW_DATASET_IDS，无法检索 RAGFlow 知识库。")

        # 去除基础 URL 尾部斜杠，拼接检索端点
        url = settings.ragflow_base_url.rstrip("/") + "/api/v1/retrieval"

        # 构建 RAGFlow API 请求体
        payload: dict[str, Any] = {
            "question": question,  # 查询文本
            "dataset_ids": dataset_ids,  # 要检索的数据集 ID 列表
            "page": 1,  # 页码，从第 1 页开始
            "page_size": max(1, top_k),  # 每页数量，至少为 1
            "similarity_threshold": settings.ragflow_similarity_threshold,  # 相似度阈值，低于此值的结果会被过滤
            "vector_similarity_weight": settings.ragflow_vector_similarity_weight,  # 向量相似度在混合检索中的权重
            "top_k": settings.ragflow_top_k,  # RAGFlow 内部检索的最大返回数量
            "keyword": settings.ragflow_keyword,  # 可选的关键词过滤
            "highlight": settings.ragflow_highlight,  # 是否返回高亮片段
        }

        # 构建请求头，使用 Bearer Token 认证
        headers = {
            "Authorization": f"Bearer {settings.ragflow_api_key}",
            "Content-Type": "application/json",
        }

        # 发送 POST 请求，超时时间设为 30 秒
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(url, json=payload, headers=headers)
            response.raise_for_status()  # 非 2xx 状态码抛出异常

        # 解析响应 JSON
        body = response.json()

        # RAGFlow 返回 code=0 表示成功，否则抛出异常
        if body.get("code") != 0:
            raise RuntimeError(f"RAGFlow 检索失败：{body}")

        # 从响应中提取 chunks 列表，若无则为空列表
        chunks = body.get("data", {}).get("chunks", [])

        # 将每个 chunk 转换为标准 RetrievedContext 对象，并限制返回数量
        return [
            self._to_retrieved_context(
                chunk=chunk,
                index=index,
                category_id=category_id,
            )
            for index, chunk in enumerate(chunks[:top_k])
        ]

    def _to_retrieved_context(
        self,
        chunk: dict[str, Any],
        index: int,
        category_id: int | None = None,
    ) -> RetrievedContext:
        """
        将 RAGFlow 的 chunk 数据转换为标准的 RetrievedContext 对象。

        Args:
            chunk: RAGFlow API 返回的单个 chunk 数据
            index: 当前 chunk 在结果列表中的索引（从 0 开始）
            category_id: 可选的知识分类 ID

        Returns:
            转换后的 RetrievedContext 对象
        """
        # 将字符串 ID 转换为稳定的正整数（兼容 Java Long 类型）
        chunk_id = self._stable_int_id(chunk.get("id"), fallback=index + 1)
        document_id = self._stable_int_id(chunk.get("document_id"), fallback=chunk_id)

        # 提取内容，优先使用 content，若无则用 highlight，最后兜底空字符串
        content = self._clean_text(
            chunk.get("content")
            or chunk.get("highlight")
            or ""
        )

        # 提取文档标题，按优先级获取
        document_title = (
            chunk.get("document_keyword")
            or chunk.get("doc_name")
            or chunk.get("document_name")
            or "RAGFlow 知识文档"  # 兜底默认值
        )

        # 提取相似度分数
        score = float(chunk.get("similarity") or 0.0)

        # 构造并返回标准化的 RetrievedContext 对象
        return RetrievedContext(
            chunk_id=chunk_id,
            document_id=document_id,
            chunk_no=index + 1,  # chunk 序号从 1 开始
            document_title=document_title,
            category_name="RAGFlow",  # 固定分类名称
            content=content,
            final_score=score,
            match_type=self._infer_match_type(chunk),  # 推断匹配类型
        )

    def _infer_match_type(self, chunk: dict[str, Any]) -> str:
        """
        根据 chunk 中的相似度信息推断匹配类型。

        Args:
            chunk: RAGFlow API 返回的单个 chunk 数据

        Returns:
            匹配类型字符串：'BOTH' | 'TEXT' | 'VECTOR' | 'RAGFLOW'
        """
        # 提取文本匹配相似度和向量匹配相似度
        term_similarity = float(chunk.get("term_similarity") or 0.0)
        vector_similarity = float(chunk.get("vector_similarity") or 0.0)

        # 根据两者是否大于 0 判断匹配类型
        if term_similarity > 0 and vector_similarity > 0:
            return "BOTH"  # 同时命中文本和向量匹配

        if term_similarity > 0:
            return "TEXT"  # 仅命中文本匹配

        if vector_similarity > 0:
            return "VECTOR"  # 仅命中向量匹配

        return "RAGFLOW"  # 兜底类型，表示来自 RAGFlow

    def _mock_retrieve(
        self,
        question: str,
        top_k: int,
        category_id: int | None = None,
    ) -> list[RetrievedContext]:
        """
        生成模拟检索结果，用于开发和测试环境。

        Args:
            question: 用户查询问题（会在模拟内容中展示）
            top_k: 返回的最大结果数量
            category_id: 可选的知识分类 ID（未使用）

        Returns:
            模拟的 RetrievedContext 列表
        """
        # 构造两个模拟的上下文片段
        contexts = [
            RetrievedContext(
                chunk_id=10001,
                document_id=20001,
                chunk_no=1,
                document_title="Python AI 服务接入说明（示例）",
                category_name="系统说明",
                content=(
                    "这是第一阶段的 mock 知识片段。当前服务已经完成 FastAPI 接口骨架、"
                    "RAG DTO、Assistant DTO 和 SSE 流式响应。后续会将这里替换成 "
                    "RAGFlow 检索结果。"
                ),
                final_score=0.99,
                match_type="MOCK",
            ),
            RetrievedContext(
                chunk_id=10002,
                document_id=20001,
                chunk_no=2,
                document_title="Python AI 服务接入说明（示例）",
                category_name="系统说明",
                content=(
                    f"用户问题是：{question}。当前 mock 模式只用于验证链路是否跑通。"
                ),
                final_score=0.88,
                match_type="MOCK",
            ),
        ]

        # 按 top_k 截断返回
        return contexts[:top_k]

    @staticmethod
    def _parse_dataset_ids(raw: str | None) -> list[str]:
        """
        解析逗号分隔的数据集 ID 字符串。

        Args:
            raw: 逗号分隔的字符串，如 "ds1, ds2, ds3"

        Returns:
            去除空白后的数据集 ID 列表
        """
        if not raw:
            return []

        return [
            item.strip()  # 去除前后空白
            for item in raw.split(",")  # 按逗号分割
            if item.strip()  # 过滤空字符串
        ]

    @staticmethod
    def _clean_text(text: str) -> str:
        """
        清洗文本内容，移除 HTML 标签和多余空白。

        Args:
            text: 待清洗的原始文本

        Returns:
            清洗后的纯文本
        """
        if not text:
            return ""

        # 移除 RAGFlow 返回的高亮标签
        text = text.replace("<em>", "").replace("</em>", "")
        # 将多个空白字符压缩为单个空格
        text = re.sub(r"\s+", " ", text)

        # 去除首尾空格
        return text.strip()

    @staticmethod
    def _stable_int_id(value: Any, fallback: int) -> int:
        """
        将任意值转换为稳定的正整数 ID。

        RAGFlow 的 chunk/document id 通常是字符串格式。
        旧 Java DTO 使用 Long 类型，所以需要生成稳定的正整数保证兼容性。

        Args:
            value: 待转换的值（通常是字符串 ID）
            fallback: 转换失败时的备选值

        Returns:
            转换后的正整数 ID
        """
        if value is None:
            return fallback

        text = str(value)

        # 如果已经是数字字符串，直接转换
        if text.isdigit():
            return int(text)

        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return int(digest[:15], 16) % 9_000_000_000 + 1_000_000_000