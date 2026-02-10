"""
PyPDF converter for extracting text from PDF documents.

Uses PyMuPDF (fitz) for lightweight PDF text extraction.
"""

from pathlib import Path
from typing import List

import structlog

from app.services.rag_test.converters.base import BaseConverter

logger = structlog.get_logger(__name__)


class PyPDFConverter(BaseConverter):
    """
    PyMuPDF-based PDF converter.

    Lightweight PDF text extraction using PyMuPDF (fitz).
    Good for simple PDFs without complex formatting needs.
    """

    @property
    def name(self) -> str:
        return "pypdf"

    @property
    def supported_extensions(self) -> List[str]:
        return [".pdf"]

    def __init__(self):
        self._fitz = None

    def _get_fitz(self):
        """Lazy initialization of PyMuPDF."""
        if self._fitz is None:
            try:
                import fitz  # PyMuPDF

                self._fitz = fitz
            except ImportError as e:
                raise ImportError(
                    "PyMuPDF is not installed. Please install it with: pip install pymupdf"
                ) from e
        return self._fitz

    def convert(self, file_path: Path) -> str:
        """
        Convert a PDF to Markdown using PyMuPDF.

        Args:
            file_path: Path to the PDF file

        Returns:
            Markdown content (plain text with basic formatting)
        """
        file_path = Path(file_path)
        fitz = self._get_fitz()

        logger.info(f"Converting with PyMuPDF: {file_path}")

        doc = fitz.open(str(file_path))
        markdown_parts = []

        for page_num, page in enumerate(doc, 1):
            # Add page header
            markdown_parts.append(f"\n## Page {page_num}\n")

            # Extract text with basic formatting
            text = page.get_text("text")

            # Clean up the text
            lines = []
            for line in text.split("\n"):
                line = line.strip()
                if line:
                    lines.append(line)

            markdown_parts.append("\n".join(lines))

        doc.close()

        return "\n\n".join(markdown_parts)
