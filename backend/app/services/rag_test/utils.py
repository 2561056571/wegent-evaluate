"""
Utility functions for RAG Pipeline Testing.
"""

import hashlib
import os
import tempfile
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import structlog

logger = structlog.get_logger(__name__)


def get_timestamp() -> str:
    """Get current timestamp in format: YYYYMMDD_HHMMSS"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def generate_chunk_id(content: str, source_file: str, index: int) -> str:
    """Generate a unique chunk ID based on content hash and index."""
    hash_input = f"{source_file}:{index}:{content[:100]}"
    hash_value = hashlib.md5(hash_input.encode()).hexdigest()[:8]
    return f"chunk_{hash_value}_{index:04d}"


def ensure_directory(path: Path) -> Path:
    """Ensure directory exists, create if not."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_temp_directory() -> Path:
    """Get or create a temporary directory for RAG test."""
    temp_dir = Path(tempfile.gettempdir()) / "rag_test"
    temp_dir.mkdir(parents=True, exist_ok=True)
    return temp_dir


def get_supported_files(
    directory: Path, extensions: List[str], recursive: bool = True
) -> List[Path]:
    """
    Get all files with specified extensions from a directory.

    Args:
        directory: Directory to search
        extensions: List of file extensions (e.g., ['.pdf', '.docx'])
        recursive: Whether to search recursively

    Returns:
        List of file paths
    """
    directory = Path(directory)
    if not directory.exists():
        logger.warning(f"Directory does not exist: {directory}")
        return []

    files = []
    extensions_lower = [ext.lower() for ext in extensions]

    if recursive:
        for ext in extensions_lower:
            # Handle both with and without dot prefix
            pattern = f"**/*{ext}" if ext.startswith(".") else f"**/*.{ext}"
            files.extend(directory.glob(pattern))
    else:
        for ext in extensions_lower:
            pattern = f"*{ext}" if ext.startswith(".") else f"*.{ext}"
            files.extend(directory.glob(pattern))

    # Sort by file path for consistent ordering
    return sorted(set(files))


def sanitize_filename(filename: str) -> str:
    """Sanitize filename by removing/replacing invalid characters."""
    invalid_chars = '<>:"/\\|?*'
    for char in invalid_chars:
        filename = filename.replace(char, "_")
    return filename


def calculate_file_hash(file_path: Path) -> str:
    """Calculate MD5 hash of a file."""
    hash_md5 = hashlib.md5()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(4096), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


def format_file_size(size_bytes: int) -> str:
    """Format file size in human-readable format."""
    for unit in ["B", "KB", "MB", "GB"]:
        if size_bytes < 1024:
            return f"{size_bytes:.2f} {unit}"
        size_bytes /= 1024
    return f"{size_bytes:.2f} TB"


def load_queries_from_file(file_path: Path) -> List[str]:
    """
    Load queries from a text file (one query per line).

    Args:
        file_path: Path to the queries file

    Returns:
        List of query strings
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Queries file not found: {file_path}")

    queries = []
    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):  # Skip empty lines and comments
                queries.append(line)

    logger.info(f"Loaded {len(queries)} queries from {file_path}")
    return queries
