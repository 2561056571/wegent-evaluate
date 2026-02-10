"""
Retriever for vector-based document retrieval.
"""

from typing import List, Tuple

import structlog

from app.services.rag_test.embeddings.qwen_embedding import QwenEmbedding
from app.services.rag_test.splitters.base import Chunk
from app.services.rag_test.vectorstore.faiss_store import FAISSStore

logger = structlog.get_logger(__name__)


class Retriever:
    """
    Document retriever combining embedding and vector store.
    """

    def __init__(
        self,
        embedding_client: QwenEmbedding,
        vectorstore: FAISSStore,
        top_k: int = 5,
    ):
        """
        Initialize the retriever.

        Args:
            embedding_client: Embedding client for query encoding
            vectorstore: Vector store for similarity search
            top_k: Default number of results to return
        """
        self.embedding_client = embedding_client
        self.vectorstore = vectorstore
        self.top_k = top_k

    def retrieve(
        self,
        query: str,
        top_k: int = None,
    ) -> List[Tuple[Chunk, float]]:
        """
        Retrieve relevant chunks for a query.

        Args:
            query: Query text
            top_k: Number of results (default: self.top_k)

        Returns:
            List of (Chunk, similarity_score) tuples
        """
        top_k = top_k or self.top_k

        # Embed query
        query_embedding = self.embedding_client.embed(query)

        # Search vector store
        results = self.vectorstore.search(query_embedding, top_k=top_k)

        logger.debug(
            f"Retrieved {len(results)} chunks for query",
            query_preview=query[:50],
            top_k=top_k,
        )

        return results

    def retrieve_texts(
        self,
        query: str,
        top_k: int = None,
    ) -> List[str]:
        """
        Retrieve relevant chunk texts for a query.

        Args:
            query: Query text
            top_k: Number of results (default: self.top_k)

        Returns:
            List of chunk content strings
        """
        results = self.retrieve(query, top_k)
        return [chunk.content for chunk, _ in results]
