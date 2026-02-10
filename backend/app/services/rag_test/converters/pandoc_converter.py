"""
Pandoc converter for converting documents to Markdown.

Pandoc is a universal document converter supporting many formats.
"""

from pathlib import Path
from typing import List

import structlog

from app.services.rag_test.converters.base import BaseConverter

logger = structlog.get_logger(__name__)


class PandocConverter(BaseConverter):
    """
    Pandoc-based document converter.

    Uses pypandoc to convert various document formats to Markdown.
    Requires pandoc to be installed on the system.
    """

    @property
    def name(self) -> str:
        return "pandoc"

    @property
    def supported_extensions(self) -> List[str]:
        return [".pdf", ".pptx", ".ppt", ".docx", ".doc", ".md", ".txt", ".html", ".rst"]

    def __init__(self):
        self._pypandoc = None

    def _get_pypandoc(self):
        """Lazy initialization of pypandoc."""
        if self._pypandoc is None:
            try:
                import pypandoc

                self._pypandoc = pypandoc
            except ImportError as e:
                raise ImportError(
                    "pypandoc is not installed. Please install it with: pip install pypandoc"
                ) from e
        return self._pypandoc

    def convert(self, file_path: Path) -> str:
        """
        Convert a document to Markdown using Pandoc.

        Args:
            file_path: Path to the document

        Returns:
            Markdown content
        """
        file_path = Path(file_path)
        pypandoc = self._get_pypandoc()

        logger.info(f"Converting with Pandoc: {file_path}")

        # For plain text, read directly
        if file_path.suffix.lower() == ".txt":
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()

        # For markdown, read directly
        if file_path.suffix.lower() == ".md":
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()

        # Determine input format
        format_map = {
            ".pdf": "pdf",
            ".docx": "docx",
            ".doc": "doc",
            ".pptx": "pptx",
            ".ppt": "ppt",
            ".html": "html",
            ".rst": "rst",
        }
        input_format = format_map.get(file_path.suffix.lower())

        # Convert using pandoc
        markdown_content = pypandoc.convert_file(
            str(file_path),
            "markdown",
            format=input_format,
        )

        return markdown_content
