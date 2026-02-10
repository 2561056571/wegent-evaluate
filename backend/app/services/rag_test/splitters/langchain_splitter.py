"""
LangChain-based Markdown splitter.

Uses MarkdownHeaderTextSplitter followed by RecursiveCharacterTextSplitter.
"""

from typing import List, Tuple

import structlog

from app.services.rag_test.splitters.base import BaseSplitter, Chunk

logger = structlog.get_logger(__name__)


class LangChainSplitter(BaseSplitter):
    """
    LangChain-based Markdown splitter.

    Splitting strategy:
    1. First split by Markdown headers using MarkdownHeaderTextSplitter
    2. Then recursively split large sections using RecursiveCharacterTextSplitter
    """

    def __init__(
        self,
        chunk_size: int = 1024,
        chunk_overlap: int = 50,
        headers_to_split_on: List[Tuple[str, str]] = None,
    ):
        """
        Initialize the LangChain splitter.

        Args:
            chunk_size: Maximum size of each chunk
            chunk_overlap: Overlap between consecutive chunks
            headers_to_split_on: List of (header_marker, header_name) tuples
        """
        super().__init__(chunk_size, chunk_overlap)
        self.headers_to_split_on = headers_to_split_on or [
            ("#", "Header 1"),
            ("##", "Header 2"),
            ("###", "Header 3"),
        ]

    @property
    def name(self) -> str:
        return "langchain"

    def split(self, markdown_content: str, source_file: str) -> List[Chunk]:
        """
        Split Markdown content using LangChain splitters.

        Args:
            markdown_content: Markdown text to split
            source_file: Source file name for metadata

        Returns:
            List of Chunk objects
        """
        try:
            from langchain_text_splitters import (
                MarkdownHeaderTextSplitter,
                RecursiveCharacterTextSplitter,
            )
        except ImportError:
            try:
                from langchain.text_splitter import (
                    MarkdownHeaderTextSplitter,
                    RecursiveCharacterTextSplitter,
                )
            except ImportError as e:
                raise ImportError(
                    "langchain is not installed. Please install it with: pip install langchain"
                ) from e

        logger.info(
            f"Splitting with LangChain",
            source_file=source_file,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        # Step 1: Split by markdown headers
        markdown_splitter = MarkdownHeaderTextSplitter(
            headers_to_split_on=self.headers_to_split_on,
            strip_headers=False,  # Keep headers in content
        )

        try:
            md_header_splits = markdown_splitter.split_text(markdown_content)
        except Exception as e:
            logger.warning(f"Header splitting failed, using full content: {e}")
            # Fallback: treat entire content as single document
            from langchain_core.documents import Document

            md_header_splits = [
                Document(page_content=markdown_content, metadata={"source": source_file})
            ]

        # Step 2: Recursively split large sections
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )

        final_docs = text_splitter.split_documents(md_header_splits)

        # Convert to Chunk objects
        chunks = []
        for idx, doc in enumerate(final_docs):
            metadata = dict(doc.metadata) if doc.metadata else {}
            metadata["source"] = source_file
            metadata["splitter"] = self.name
            metadata["chunk_index"] = idx

            chunk = self._create_chunk(
                content=doc.page_content,
                source_file=source_file,
                index=idx,
                metadata=metadata,
            )
            chunks.append(chunk)

        logger.info(
            f"LangChain split complete",
            source_file=source_file,
            num_chunks=len(chunks),
        )

        return chunks
