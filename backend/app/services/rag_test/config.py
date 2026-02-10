"""
Configuration models for RAG Pipeline Testing.

This module defines Pydantic models for configuring RAG tests,
reusing existing RAGAS LLM and Embedding configurations from the main project.
"""

import os
from typing import List, Literal, Optional, Tuple

from pydantic import BaseModel, Field

from app.core.config import settings


class SplitterConfig(BaseModel):
    """Splitter configuration."""

    name: Literal["langchain", "llamaindex"] = "langchain"
    chunk_size: int = 1024
    chunk_overlap: int = 50
    headers_to_split_on: List[Tuple[str, str]] = [
        ("#", "Header 1"),
        ("##", "Header 2"),
        ("###", "Header 3"),
    ]

    class Config:
        frozen = False


class EmbeddingConfig(BaseModel):
    """Embedding configuration - reuses existing RAGAS configuration."""

    model: str = Field(default_factory=lambda: settings.RAGAS_EMBEDDING_MODEL)
    api_key: str = Field(default_factory=lambda: settings.RAGAS_EMBEDDING_API_KEY)
    base_url: str = Field(default_factory=lambda: settings.RAGAS_EMBEDDING_BASE_URL)


class LLMConfig(BaseModel):
    """LLM configuration for query rewriting, answer generation, and RAGAS evaluation."""

    # GLM for query rewriting and answer generation
    glm_model: str = Field(default_factory=lambda: os.getenv("GLM_MODEL", "glm-4"))
    glm_api_key: str = Field(default_factory=lambda: os.getenv("GLM_API_KEY", ""))
    glm_base_url: str = Field(
        default_factory=lambda: os.getenv(
            "GLM_BASE_URL", "https://open.bigmodel.cn/api/paas/v4"
        )
    )

    # RAGAS evaluation LLM - reuses existing configuration
    ragas_model: str = Field(default_factory=lambda: settings.RAGAS_LLM_MODEL)
    ragas_api_key: str = Field(default_factory=lambda: settings.RAGAS_LLM_API_KEY)
    ragas_base_url: str = Field(default_factory=lambda: settings.RAGAS_LLM_BASE_URL)


class RetrievalConfig(BaseModel):
    """Retrieval configuration."""

    top_k: int = 5


class RAGTestConfig(BaseModel):
    """Complete RAG test configuration."""

    # Required paths
    source_directory: str
    queries_file: str
    output_directory: str

    # Converter and splitter selection
    converters: List[
        Literal["docling", "marker", "pandoc", "pypdf", "unstructured"]
    ] = ["docling"]
    splitter: SplitterConfig = Field(default_factory=SplitterConfig)

    # Component configurations
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)

    # Optional: temporary directory for intermediate files
    temp_directory: Optional[str] = None

    class Config:
        arbitrary_types_allowed = True


# Available converters
AVAILABLE_CONVERTERS = ["docling", "marker", "pandoc", "pypdf", "unstructured"]

# Available splitters
AVAILABLE_SPLITTERS = ["langchain", "llamaindex"]
