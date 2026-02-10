"""
Base class for document to Markdown converters.
"""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Tuple

import structlog

from app.services.rag_test.utils import ensure_directory, sanitize_filename

logger = structlog.get_logger(__name__)


class ConversionResult:
    """Result of a document conversion."""

    def __init__(
        self,
        source_file: Path,
        output_file: Optional[Path] = None,
        success: bool = True,
        error: Optional[str] = None,
        markdown_content: Optional[str] = None,
    ):
        self.source_file = source_file
        self.output_file = output_file
        self.success = success
        self.error = error
        self.markdown_content = markdown_content


class BaseConverter(ABC):
    """Abstract base class for document to Markdown converters."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Get the converter name."""
        pass

    @property
    @abstractmethod
    def supported_extensions(self) -> List[str]:
        """Get list of supported file extensions (with dot, e.g., '.pdf')."""
        pass

    @abstractmethod
    def convert(self, file_path: Path) -> str:
        """
        Convert a single file to Markdown.

        Args:
            file_path: Path to the file to convert

        Returns:
            Markdown content as string

        Raises:
            Exception: If conversion fails
        """
        pass

    def is_supported(self, file_path: Path) -> bool:
        """Check if the file is supported by this converter."""
        return file_path.suffix.lower() in [
            ext.lower() for ext in self.supported_extensions
        ]

    def convert_file(
        self, file_path: Path, output_dir: Optional[Path] = None
    ) -> ConversionResult:
        """
        Convert a single file and optionally save to output directory.

        Args:
            file_path: Path to the file to convert
            output_dir: Optional output directory to save the Markdown file

        Returns:
            ConversionResult with conversion status and output
        """
        file_path = Path(file_path)

        if not file_path.exists():
            return ConversionResult(
                source_file=file_path,
                success=False,
                error=f"File not found: {file_path}",
            )

        if not self.is_supported(file_path):
            return ConversionResult(
                source_file=file_path,
                success=False,
                error=f"Unsupported file format: {file_path.suffix}",
            )

        try:
            logger.info(f"Converting file with {self.name}", file=str(file_path))
            markdown_content = self.convert(file_path)

            output_file = None
            if output_dir:
                output_dir = ensure_directory(output_dir)
                output_filename = sanitize_filename(file_path.stem) + ".md"
                output_file = output_dir / output_filename
                with open(output_file, "w", encoding="utf-8") as f:
                    f.write(markdown_content)
                logger.info(f"Saved markdown to {output_file}")

            return ConversionResult(
                source_file=file_path,
                output_file=output_file,
                success=True,
                markdown_content=markdown_content,
            )

        except Exception as e:
            logger.exception(f"Conversion failed for {file_path}", error=str(e))
            return ConversionResult(
                source_file=file_path,
                success=False,
                error=str(e),
            )

    def convert_directory(
        self, source_dir: Path, output_dir: Path, recursive: bool = True
    ) -> Tuple[List[ConversionResult], int, int]:
        """
        Convert all supported files in a directory.

        Args:
            source_dir: Source directory containing documents
            output_dir: Output directory for Markdown files
            recursive: Whether to search recursively

        Returns:
            Tuple of (results list, success count, failure count)
        """
        source_dir = Path(source_dir)
        output_dir = ensure_directory(output_dir)

        if not source_dir.exists():
            logger.error(f"Source directory does not exist: {source_dir}")
            return [], 0, 0

        # Find all supported files
        files = []
        for ext in self.supported_extensions:
            pattern = f"**/*{ext}" if recursive else f"*{ext}"
            files.extend(source_dir.glob(pattern))

        files = sorted(set(files))
        logger.info(
            f"Found {len(files)} files to convert with {self.name}",
            source_dir=str(source_dir),
        )

        results = []
        success_count = 0
        failure_count = 0

        for file_path in files:
            # Maintain directory structure in output
            relative_path = file_path.relative_to(source_dir)
            file_output_dir = output_dir / relative_path.parent
            ensure_directory(file_output_dir)

            result = self.convert_file(file_path, file_output_dir)
            results.append(result)

            if result.success:
                success_count += 1
            else:
                failure_count += 1

        logger.info(
            f"Conversion complete: {success_count} succeeded, {failure_count} failed"
        )
        return results, success_count, failure_count
