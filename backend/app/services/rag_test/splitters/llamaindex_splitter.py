"""
LlamaIndex-based Markdown splitter.

Uses MarkdownNodeParser followed by SentenceSplitter.
"""

from typing import List

import structlog

from app.services.rag_test.splitters.base import BaseSplitter, Chunk

logger = structlog.get_logger(__name__)


class LlamaIndexSplitter(BaseSplitter):
    """
    LlamaIndex-based Markdown splitter.

    Splitting strategy:
    1. First parse Markdown structure using MarkdownNodeParser
    2. Then split by sentences using SentenceSplitter
    """

    @property
    def name(self) -> str:
        return "llamaindex"

    def split(self, markdown_content: str, source_file: str) -> List[Chunk]:
        """
        Split Markdown content using LlamaIndex splitters.

        Args:
            markdown_content: Markdown text to split
            source_file: Source file name for metadata

        Returns:
            List of Chunk objects
        """
        try:
            from llama_index.core import Document
            from llama_index.core.node_parser import (
                MarkdownNodeParser,
                SentenceSplitter,
            )
        except ImportError as e:
            raise ImportError(
                "llama-index-core is not installed. Please install it with: pip install llama-index-core"
            ) from e

        logger.info(
            f"Splitting with LlamaIndex",
            source_file=source_file,
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        # Create LlamaIndex Document
        documents = [
            Document(
                text=markdown_content,
                metadata={"source": source_file},
            )
        ]

        # Step 1: Parse Markdown structure
        markdown_parser = MarkdownNodeParser()
        try:
            nodes = markdown_parser.get_nodes_from_documents(documents)
        except Exception as e:
            logger.warning(f"Markdown parsing failed, using raw document: {e}")
            nodes = documents

        # Step 2: Split by sentences
        sentence_splitter = SentenceSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
        )

        final_nodes = sentence_splitter.get_nodes_from_documents(nodes)

        # Convert to Chunk objects
        chunks = []
        for idx, node in enumerate(final_nodes):
            # Extract metadata from node
            metadata = dict(node.metadata) if hasattr(node, "metadata") else {}
            metadata["source"] = source_file
            metadata["splitter"] = self.name
            metadata["chunk_index"] = idx

            # Get text content
            if hasattr(node, "text"):
                content = node.text
            elif hasattr(node, "get_content"):
                content = node.get_content()
            else:
                content = str(node)

            chunk = self._create_chunk(
                content=content,
                source_file=source_file,
                index=idx,
                metadata=metadata,
            )
            chunks.append(chunk)

        logger.info(
            f"LlamaIndex split complete",
            source_file=source_file,
            num_chunks=len(chunks),
        )

        return chunks
