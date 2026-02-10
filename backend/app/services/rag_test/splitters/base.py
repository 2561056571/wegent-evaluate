"""
Base class for Markdown text splitters.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import structlog

from app.services.rag_test.utils import generate_chunk_id

logger = structlog.get_logger(__name__)


@dataclass
class Chunk:
    """Represents a chunk of text after splitting."""

    chunk_id: str
    content: str
    source_file: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """Ensure metadata is a dict."""
        if self.metadata is None:
            self.metadata = {}

    def to_dict(self) -> Dict[str, Any]:
        """Convert chunk to dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "content": self.content,
            "source_file": self.source_file,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Chunk":
        """Create chunk from dictionary."""
        return cls(
            chunk_id=data["chunk_id"],
            content=data["content"],
            source_file=data["source_file"],
            metadata=data.get("metadata", {}),
        )


class BaseSplitter(ABC):
    """Abstract base class for Markdown text splitters."""

    def __init__(self, chunk_size: int = 1024, chunk_overlap: int = 50):
        """
        Initialize the splitter.

        Args:
            chunk_size: Maximum size of each chunk
            chunk_overlap: Overlap between consecutive chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    @property
    @abstractmethod
    def name(self) -> str:
        """Get the splitter name."""
        pass

    @abstractmethod
    def split(self, markdown_content: str, source_file: str) -> List[Chunk]:
        """
        Split Markdown content into chunks.

        Args:
            markdown_content: Markdown text to split
            source_file: Source file name for metadata

        Returns:
            List of Chunk objects
        """
        pass

    def split_file(self, file_path: Path) -> List[Chunk]:
        """
        Split a Markdown file into chunks.

        Args:
            file_path: Path to the Markdown file

        Returns:
            List of Chunk objects
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read()

        return self.split(content, str(file_path))

    def split_files(self, file_paths: List[Path]) -> List[Chunk]:
        """
        Split multiple Markdown files into chunks.

        Args:
            file_paths: List of paths to Markdown files

        Returns:
            Combined list of Chunk objects from all files
        """
        all_chunks = []
        for file_path in file_paths:
            try:
                chunks = self.split_file(file_path)
                all_chunks.extend(chunks)
                logger.info(
                    f"Split {file_path} into {len(chunks)} chunks",
                    splitter=self.name,
                )
            except Exception as e:
                logger.exception(f"Failed to split {file_path}", error=str(e))

        return all_chunks

    def _create_chunk(
        self,
        content: str,
        source_file: str,
        index: int,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Chunk:
        """
        Create a Chunk object with generated ID.

        Args:
            content: Chunk content
            source_file: Source file name
            index: Chunk index
            metadata: Optional metadata dict

        Returns:
            Chunk object
        """
        chunk_id = generate_chunk_id(content, source_file, index)
        return Chunk(
            chunk_id=chunk_id,
            content=content,
            source_file=source_file,
            metadata=metadata or {},
        )
