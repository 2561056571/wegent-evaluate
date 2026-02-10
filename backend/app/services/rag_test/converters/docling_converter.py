"""
Docling converter for converting documents to Markdown.

Docling supports: PDF, PPT, Word, MD, TXT with complex document structure extraction.
"""

from pathlib import Path
from typing import List

import structlog

from app.services.rag_test.converters.base import BaseConverter

logger = structlog.get_logger(__name__)


class DoclingConverter(BaseConverter):
    """
    Docling-based document converter.

    Supports PDF, PowerPoint, Word, Markdown, and plain text files.
    Preserves document structure including headings, tables, and lists.
    """

    @property
    def name(self) -> str:
        return "docling"

    @property
    def supported_extensions(self) -> List[str]:
        return [".pdf", ".pptx", ".ppt", ".docx", ".doc", ".md", ".txt"]

    def __init__(self):
        self._converter = None

    def _get_converter(self):
        """Lazy initialization of docling converter."""
        if self._converter is None:
            try:
                from docling.document_converter import DocumentConverter

                self._converter = DocumentConverter()
            except ImportError as e:
                raise ImportError(
                    "docling is not installed. Please install it with: pip install docling"
                ) from e
        return self._converter

    def convert(self, file_path: Path) -> str:
        """
        Convert a document to Markdown using Docling.

        Args:
            file_path: Path to the document

        Returns:
            Markdown content
        """
        file_path = Path(file_path)
        converter = self._get_converter()

        logger.info(f"Converting with Docling: {file_path}")

        # For plain text and markdown, read directly
        if file_path.suffix.lower() in [".txt", ".md"]:
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()

        # Use Docling for other formats
        result = converter.convert(str(file_path))

        # Export to markdown
        markdown_content = result.document.export_to_markdown()

        return markdown_content
