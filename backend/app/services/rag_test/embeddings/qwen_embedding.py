"""
Qwen Embedding client for text embedding generation.

Reuses the existing RAGAS embedding configuration from the main project.
"""

from typing import List, Optional

import structlog
from langchain_openai import OpenAIEmbeddings

from app.core.config import settings

logger = structlog.get_logger(__name__)


class QwenEmbedding:
    """
    Qwen Embedding client using OpenAI-compatible API.

    Reuses the existing RAGAS embedding configuration.
    """

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        """
        Initialize the embedding client.

        Args:
            model: Embedding model name (default: from settings)
            api_key: API key (default: from settings)
            base_url: API base URL (default: from settings)
        """
        self.model = model or settings.RAGAS_EMBEDDING_MODEL
        self.api_key = api_key or settings.RAGAS_EMBEDDING_API_KEY
        self.base_url = base_url or settings.RAGAS_EMBEDDING_BASE_URL
        self._client = None
        self._dimension = None

    @property
    def client(self) -> OpenAIEmbeddings:
        """Get or create the embedding client."""
        if self._client is None:
            self._client = OpenAIEmbeddings(
                model=self.model,
                api_key=self.api_key,
                base_url=self.base_url,
            )
            logger.info(
                f"Initialized Qwen embedding client",
                model=self.model,
                base_url=self.base_url,
            )
        return self._client

    @property
    def dimension(self) -> int:
        """Get the embedding dimension."""
        if self._dimension is None:
            # Generate a test embedding to determine dimension
            test_embedding = self.embed("test")
            self._dimension = len(test_embedding)
            logger.info(f"Embedding dimension: {self._dimension}")
        return self._dimension

    def embed(self, text: str) -> List[float]:
        """
        Generate embedding for a single text.

        Args:
            text: Text to embed

        Returns:
            Embedding vector as list of floats
        """
        try:
            embedding = self.client.embed_query(text)
            return embedding
        except Exception as e:
            logger.exception(f"Embedding failed for text", error=str(e))
            raise

    def embed_batch(
        self, texts: List[str], batch_size: int = 32
    ) -> List[List[float]]:
        """
        Generate embeddings for multiple texts in batches.

        Args:
            texts: List of texts to embed
            batch_size: Number of texts per batch

        Returns:
            List of embedding vectors
        """
        all_embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            try:
                embeddings = self.client.embed_documents(batch)
                all_embeddings.extend(embeddings)
                logger.debug(
                    f"Embedded batch {i // batch_size + 1}",
                    batch_size=len(batch),
                )
            except Exception as e:
                logger.exception(f"Batch embedding failed", error=str(e), batch_index=i)
                raise

        return all_embeddings
