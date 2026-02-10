"""
Marker converter for converting PDF documents to Markdown.

Marker is specialized for PDF conversion with good structure preservation.
"""

from pathlib import Path
from typing import List

import structlog

from app.services.rag_test.converters.base import BaseConverter

logger = structlog.get_logger(__name__)


class MarkerConverter(BaseConverter):
    """
    Marker-based PDF converter.

    Specialized for PDF to Markdown conversion with structure preservation.
    """

    @property
    def name(self) -> str:
        return "marker"

    @property
    def supported_extensions(self) -> List[str]:
        return [".pdf"]

    def __init__(self):
        self._converter = None

    def _get_converter(self):
        """Lazy initialization of marker converter."""
        if self._converter is None:
            try:
                from marker.converters.pdf import PdfConverter
                from marker.models import create_model_dict

                # Create model dict for marker
                self._model_dict = create_model_dict()
                self._converter = PdfConverter(artifact_dict=self._model_dict)
            except ImportError as e:
                raise ImportError(
                    "marker-pdf is not installed. Please install it with: pip install marker-pdf"
                ) from e
        return self._converter

    def convert(self, file_path: Path) -> str:
        """
        Convert a PDF to Markdown using Marker.

        Args:
            file_path: Path to the PDF file

        Returns:
            Markdown content
        """
        file_path = Path(file_path)
        converter = self._get_converter()

        logger.info(f"Converting with Marker: {file_path}")

        # Convert PDF to markdown
        rendered = converter(str(file_path))
        markdown_content = rendered.markdown

        return markdown_content
