"""
FAISS vector store for storing and retrieving embeddings.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import structlog

from app.services.rag_test.splitters.base import Chunk
from app.services.rag_test.utils import ensure_directory

logger = structlog.get_logger(__name__)


class FAISSStore:
    """
    FAISS-based vector store for efficient similarity search.
    """

    def __init__(self, dimension: int = 1536):
        """
        Initialize the FAISS store.

        Args:
            dimension: Embedding dimension
        """
        self.dimension = dimension
        self.index = None
        self.chunks: List[Chunk] = []
        self._faiss = None

    @property
    def faiss(self):
        """Lazy import of faiss."""
        if self._faiss is None:
            try:
                import faiss

                self._faiss = faiss
            except ImportError as e:
                raise ImportError(
                    "faiss is not installed. Please install it with: pip install faiss-cpu"
                ) from e
        return self._faiss

    def build_index(
        self,
        chunks: List[Chunk],
        embeddings: List[List[float]],
        index_type: str = "flat",
    ):
        """
        Build FAISS index from chunks and their embeddings.

        Args:
            chunks: List of Chunk objects
            embeddings: Corresponding embedding vectors
            index_type: Type of FAISS index ('flat' for exact search)
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Number of chunks ({len(chunks)}) must match number of embeddings ({len(embeddings)})"
            )

        if not chunks:
            logger.warning("No chunks to index")
            return

        # Determine dimension from embeddings
        self.dimension = len(embeddings[0])

        # Convert to numpy array
        vectors = np.array(embeddings).astype("float32")

        # Create index
        if index_type == "flat":
            # Exact L2 search
            self.index = self.faiss.IndexFlatL2(self.dimension)
        elif index_type == "ivf":
            # IVF index for larger datasets
            nlist = min(100, len(embeddings))
            quantizer = self.faiss.IndexFlatL2(self.dimension)
            self.index = self.faiss.IndexIVFFlat(quantizer, self.dimension, nlist)
            self.index.train(vectors)
        else:
            raise ValueError(f"Unknown index type: {index_type}")

        # Add vectors to index
        self.index.add(vectors)
        self.chunks = chunks

        logger.info(
            f"Built FAISS index",
            num_vectors=len(chunks),
            dimension=self.dimension,
            index_type=index_type,
        )

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
    ) -> List[Tuple[Chunk, float]]:
        """
        Search for similar chunks.

        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return

        Returns:
            List of (Chunk, similarity_score) tuples
        """
        if self.index is None:
            raise RuntimeError("Index not built. Call build_index() first.")

        # Ensure we don't request more than available
        top_k = min(top_k, len(self.chunks))

        # Convert query to numpy array
        query_vector = np.array([query_embedding]).astype("float32")

        # Search
        distances, indices = self.index.search(query_vector, top_k)

        # Build results
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx >= 0 and idx < len(self.chunks):
                # Convert L2 distance to similarity score (0-1 range)
                # Using: similarity = 1 / (1 + distance)
                similarity = 1.0 / (1.0 + float(distance))
                results.append((self.chunks[idx], similarity))

        return results

    def save(self, index_path: Path):
        """
        Save the index and chunks to disk.

        Args:
            index_path: Directory to save the index
        """
        if self.index is None:
            raise RuntimeError("No index to save. Call build_index() first.")

        index_path = ensure_directory(index_path)

        # Save FAISS index
        faiss_path = index_path / "index.faiss"
        self.faiss.write_index(self.index, str(faiss_path))

        # Save chunks metadata
        chunks_data = [chunk.to_dict() for chunk in self.chunks]
        chunks_path = index_path / "chunks.json"
        with open(chunks_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "dimension": self.dimension,
                    "num_chunks": len(self.chunks),
                    "chunks": chunks_data,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

        logger.info(
            f"Saved FAISS index",
            path=str(index_path),
            num_chunks=len(self.chunks),
        )

    def load(self, index_path: Path):
        """
        Load the index and chunks from disk.

        Args:
            index_path: Directory containing the saved index
        """
        index_path = Path(index_path)

        # Load FAISS index
        faiss_path = index_path / "index.faiss"
        if not faiss_path.exists():
            raise FileNotFoundError(f"FAISS index not found: {faiss_path}")

        self.index = self.faiss.read_index(str(faiss_path))

        # Load chunks metadata
        chunks_path = index_path / "chunks.json"
        if not chunks_path.exists():
            raise FileNotFoundError(f"Chunks metadata not found: {chunks_path}")

        with open(chunks_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.dimension = data["dimension"]
        self.chunks = [Chunk.from_dict(c) for c in data["chunks"]]

        logger.info(
            f"Loaded FAISS index",
            path=str(index_path),
            num_chunks=len(self.chunks),
            dimension=self.dimension,
        )

    def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the index."""
        return {
            "dimension": self.dimension,
            "num_chunks": len(self.chunks),
            "index_trained": self.index is not None,
            "total_content_length": sum(len(c.content) for c in self.chunks),
        }
