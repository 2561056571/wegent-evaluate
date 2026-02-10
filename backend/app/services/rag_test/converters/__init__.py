"""
Document converters package for converting various document formats to Markdown.
"""

from app.services.rag_test.converters.base import BaseConverter
from app.services.rag_test.converters.docling_converter import DoclingConverter
from app.services.rag_test.converters.marker_converter import MarkerConverter
from app.services.rag_test.converters.pandoc_converter import PandocConverter
from app.services.rag_test.converters.pypdf_converter import PyPDFConverter
from app.services.rag_test.converters.unstructured_converter import UnstructuredConverter

__all__ = [
    "BaseConverter",
    "DoclingConverter",
    "MarkerConverter",
    "PandocConverter",
    "PyPDFConverter",
    "UnstructuredConverter",
]


def get_converter(name: str) -> BaseConverter:
    """
    Get a converter instance by name.

    Args:
        name: Converter name ('docling', 'marker', 'pandoc', 'pypdf', 'unstructured')

    Returns:
        Converter instance

    Raises:
        ValueError: If converter name is not recognized
    """
    converters = {
        "docling": DoclingConverter,
        "marker": MarkerConverter,
        "pandoc": PandocConverter,
        "pypdf": PyPDFConverter,
        "unstructured": UnstructuredConverter,
    }

    if name not in converters:
        raise ValueError(
            f"Unknown converter: {name}. Available converters: {list(converters.keys())}"
        )

    return converters[name]()
