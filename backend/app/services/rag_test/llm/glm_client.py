"""
GLM (Zhipu AI) client for query rewriting and answer generation.
"""

import os
from typing import List, Optional

import structlog

logger = structlog.get_logger(__name__)


class GLMClient:
    """
    Zhipu GLM client for query rewriting and answer generation.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        model: str = "glm-4",
    ):
        """
        Initialize the GLM client.

        Args:
            api_key: Zhipu API key (default: from GLM_API_KEY env var)
            base_url: API base URL (default: from GLM_BASE_URL env var)
            model: Model name (default: glm-4)
        """
        self.api_key = api_key or os.getenv("GLM_API_KEY", "")
        self.base_url = base_url or os.getenv(
            "GLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"
        )
        self.model = model or os.getenv("GLM_MODEL", "glm-4")
        self._client = None

    @property
    def client(self):
        """Get or create the Zhipu client."""
        if self._client is None:
            try:
                from zhipuai import ZhipuAI

                self._client = ZhipuAI(api_key=self.api_key)
                logger.info(f"Initialized GLM client", model=self.model)
            except ImportError as e:
                raise ImportError(
                    "zhipuai is not installed. Please install it with: pip install zhipuai"
                ) from e
        return self._client

    def rewrite_query(self, original_query: str) -> str:
        """
        Rewrite/optimize a query for better RAG retrieval.

        Args:
            original_query: Original user query

        Returns:
            Optimized query string
        """
        prompt = f"""请对以下用户查询进行改写优化，使其更适合用于RAG检索：

原始查询：{original_query}

要求：
1. 保持原意
2. 补充可能的上下文
3. 使用更精确的关键词

请直接输出改写后的查询，不要有其他说明。"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
            )
            rewritten = response.choices[0].message.content.strip()
            logger.debug(
                f"Query rewritten",
                original=original_query[:50],
                rewritten=rewritten[:50],
            )
            return rewritten
        except Exception as e:
            logger.warning(f"Query rewriting failed, using original: {e}")
            return original_query

    def generate_answer(
        self,
        query: str,
        contexts: List[str],
        max_context_length: int = 8000,
    ) -> str:
        """
        Generate an answer based on retrieved contexts.

        Args:
            query: User query
            contexts: List of retrieved context texts
            max_context_length: Maximum total context length

        Returns:
            Generated answer string
        """
        # Format contexts
        context_parts = []
        total_length = 0
        for i, ctx in enumerate(contexts):
            if total_length + len(ctx) > max_context_length:
                break
            context_parts.append(f"[文档{i+1}]\n{ctx}")
            total_length += len(ctx)

        context_text = "\n\n".join(context_parts)

        prompt = f"""请基于以下检索到的文档内容回答用户问题。

检索到的文档：
{context_text}

用户问题：{query}

要求：
1. 仅基于提供的文档内容回答
2. 如果文档中没有相关信息，请明确说明
3. 回答要准确、完整

请直接回答："""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
            )
            answer = response.choices[0].message.content.strip()
            logger.debug(
                f"Answer generated",
                query_preview=query[:50],
                answer_preview=answer[:100],
            )
            return answer
        except Exception as e:
            logger.exception(f"Answer generation failed", error=str(e))
            raise
