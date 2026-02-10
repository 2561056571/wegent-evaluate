"""
Unstructured.io converter for converting documents to Markdown.

Unstructured provides general-purpose document parsing.
"""

from pathlib import Path
from typing import List

import structlog

from app.services.rag_test.converters.base import BaseConverter

logger = structlog.get_logger(__name__)


class UnstructuredConverter(BaseConverter):
    """
    Unstructured.io-based document converter.

    Uses the unstructured library for general document parsing.
    Supports multiple file formats with element-based extraction.
    """

    @property
    def name(self) -> str:
        return "unstructured"

    @property
    def supported_extensions(self) -> List[str]:
        return [".pdf", ".pptx", ".ppt", ".docx", ".doc", ".md", ".txt", ".html"]

    def convert(self, file_path: Path) -> str:
        """
        Convert a document to Markdown using Unstructured.

        Args:
            file_path: Path to the document

        Returns:
            Markdown content
        """
        file_path = Path(file_path)

        logger.info(f"Converting with Unstructured: {file_path}")

        # For plain text and markdown, read directly
        if file_path.suffix.lower() in [".txt", ".md"]:
            with open(file_path, "r", encoding="utf-8") as f:
                return f.read()

        try:
            from unstructured.partition.auto import partition
        except ImportError as e:
            raise ImportError(
                "unstructured is not installed. Please install it with: pip install unstructured"
            ) from e

        # Partition the document into elements
        elements = partition(str(file_path))

        # Convert elements to markdown
        markdown_parts = []
        current_heading_level = 0

        for element in elements:
            element_type = type(element).__name__
            text = str(element)

            if not text.strip():
                continue

            # Format based on element type
            if element_type == "Title":
                markdown_parts.append(f"\n# {text}\n")
                current_heading_level = 1
            elif element_type == "Header":
                # Increment heading level for nested headers
                level = min(current_heading_level + 1, 6)
                markdown_parts.append(f"\n{'#' * level} {text}\n")
            elif element_type == "ListItem":
                markdown_parts.append(f"- {text}")
            elif element_type == "NarrativeText":
                markdown_parts.append(f"\n{text}\n")
            elif element_type == "Table":
                # Tables are already formatted by unstructured
                markdown_parts.append(f"\n{text}\n")
            elif element_type == "Image":
                # Skip images or add placeholder
                markdown_parts.append(f"\n[Image: {text}]\n")
            else:
                # Default: treat as paragraph
                markdown_parts.append(f"\n{text}\n")

        return "\n".join(markdown_parts)
