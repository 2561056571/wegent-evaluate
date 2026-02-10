"""
Markdown splitters package for splitting Markdown content into chunks.
"""

from app.services.rag_test.splitters.base import BaseSplitter, Chunk
from app.services.rag_test.splitters.langchain_splitter import LangChainSplitter
from app.services.rag_test.splitters.llamaindex_splitter import LlamaIndexSplitter

__all__ = [
    "BaseSplitter",
    "Chunk",
    "LangChainSplitter",
    "LlamaIndexSplitter",
]


def get_splitter(
    name: str, chunk_size: int = 1024, chunk_overlap: int = 50
) -> BaseSplitter:
    """
    Get a splitter instance by name.

    Args:
        name: Splitter name ('langchain' or 'llamaindex')
        chunk_size: Maximum chunk size
        chunk_overlap: Overlap between chunks

    Returns:
        Splitter instance

    Raises:
        ValueError: If splitter name is not recognized
    """
    splitters = {
        "langchain": LangChainSplitter,
        "llamaindex": LlamaIndexSplitter,
    }

    if name not in splitters:
        raise ValueError(
            f"Unknown splitter: {name}. Available splitters: {list(splitters.keys())}"
        )

    return splitters[name](chunk_size=chunk_size, chunk_overlap=chunk_overlap)
