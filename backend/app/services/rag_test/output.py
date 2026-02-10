"""
Output handling for RAG test results.
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import structlog

from app.services.rag_test.utils import ensure_directory, get_timestamp

logger = structlog.get_logger(__name__)


class TestResult:
    """Represents a single query test result."""

    def __init__(
        self,
        query_id: int,
        original_query: str,
        rewritten_query: str,
        retrieved_chunks: List[Dict[str, Any]],
        generated_answer: str,
        ragas_scores: Dict[str, Any],
    ):
        self.query_id = query_id
        self.original_query = original_query
        self.rewritten_query = rewritten_query
        self.retrieved_chunks = retrieved_chunks
        self.generated_answer = generated_answer
        self.ragas_scores = ragas_scores
        self.overall_score = ragas_scores.get("overall_score")

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "query_id": self.query_id,
            "original_query": self.original_query,
            "rewritten_query": self.rewritten_query,
            "retrieved_chunks": self.retrieved_chunks,
            "generated_answer": self.generated_answer,
            "ragas_scores": self.ragas_scores,
            "overall_score": self.overall_score,
        }


class TestReport:
    """Complete test report for a single converter+splitter combination."""

    def __init__(
        self,
        test_id: str,
        converter: str,
        splitter: str,
        splitter_config: Dict[str, Any],
        embedding_model: str,
        llm_model: str,
        top_k: int,
        source_directory: str,
    ):
        self.test_id = test_id
        self.test_time = datetime.now().isoformat()
        self.converter = converter
        self.splitter = splitter
        self.splitter_config = splitter_config
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.top_k = top_k
        self.source_directory = source_directory
        self.statistics: Dict[str, Any] = {}
        self.results: List[TestResult] = []

    def add_result(self, result: TestResult):
        """Add a test result."""
        self.results.append(result)

    def set_statistics(
        self,
        total_source_files: int,
        total_markdown_files: int,
        total_chunks: int,
    ):
        """Set statistics."""
        self.statistics = {
            "total_source_files": total_source_files,
            "total_markdown_files": total_markdown_files,
            "total_chunks": total_chunks,
        }

    def calculate_summary(self) -> Dict[str, Any]:
        """Calculate summary statistics."""
        if not self.results:
            return {
                "total_queries": 0,
                "avg_faithfulness": None,
                "avg_answer_relevancy": None,
                "avg_context_precision": None,
                "avg_overall_score": None,
            }

        # Collect scores
        faithfulness_scores = []
        relevancy_scores = []
        precision_scores = []
        overall_scores = []

        for r in self.results:
            if r.ragas_scores.get("faithfulness") is not None:
                faithfulness_scores.append(r.ragas_scores["faithfulness"])
            if r.ragas_scores.get("answer_relevancy") is not None:
                relevancy_scores.append(r.ragas_scores["answer_relevancy"])
            if r.ragas_scores.get("context_precision") is not None:
                precision_scores.append(r.ragas_scores["context_precision"])
            if r.overall_score is not None:
                overall_scores.append(r.overall_score)

        def safe_avg(scores: List[float]) -> Optional[float]:
            return round(sum(scores) / len(scores), 4) if scores else None

        return {
            "total_queries": len(self.results),
            "avg_faithfulness": safe_avg(faithfulness_scores),
            "avg_answer_relevancy": safe_avg(relevancy_scores),
            "avg_context_precision": safe_avg(precision_scores),
            "avg_overall_score": safe_avg(overall_scores),
        }

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "test_id": self.test_id,
            "test_config": {
                "converter": self.converter,
                "splitter": self.splitter,
                "splitter_config": self.splitter_config,
                "embedding_model": self.embedding_model,
                "llm_model": self.llm_model,
                "top_k": self.top_k,
            },
            "test_time": self.test_time,
            "source_directory": self.source_directory,
            "statistics": self.statistics,
            "results": [r.to_dict() for r in self.results],
            "summary": self.calculate_summary(),
        }

    def save(self, output_dir: Path) -> Path:
        """
        Save the report to a JSON file.

        Args:
            output_dir: Output directory

        Returns:
            Path to the saved file
        """
        output_dir = ensure_directory(output_dir)
        timestamp = get_timestamp()
        filename = f"rag_test_{self.converter}_{self.splitter}_{timestamp}.json"
        output_path = output_dir / filename

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

        logger.info(f"Saved test report to {output_path}")
        return output_path


class ComparisonReport:
    """Comparison report aggregating multiple test reports."""

    def __init__(self, test_reports: List[TestReport]):
        self.test_reports = test_reports
        self.generated_time = datetime.now().isoformat()

    def generate_comparison(self) -> Dict[str, Any]:
        """Generate comparison data."""
        comparisons = []

        for report in self.test_reports:
            summary = report.calculate_summary()
            comparisons.append({
                "converter": report.converter,
                "splitter": report.splitter,
                "statistics": report.statistics,
                "scores": {
                    "avg_faithfulness": summary["avg_faithfulness"],
                    "avg_answer_relevancy": summary["avg_answer_relevancy"],
                    "avg_context_precision": summary["avg_context_precision"],
                    "avg_overall_score": summary["avg_overall_score"],
                },
                "total_queries": summary["total_queries"],
            })

        # Sort by overall score descending
        comparisons.sort(
            key=lambda x: x["scores"]["avg_overall_score"] or 0,
            reverse=True,
        )

        return {
            "generated_time": self.generated_time,
            "total_tests": len(self.test_reports),
            "comparisons": comparisons,
            "best_combination": comparisons[0] if comparisons else None,
        }

    def save(self, output_path: Path) -> Path:
        """
        Save the comparison report.

        Args:
            output_path: Output file path

        Returns:
            Path to the saved file
        """
        output_path = Path(output_path)
        ensure_directory(output_path.parent)

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(self.generate_comparison(), f, ensure_ascii=False, indent=2)

        logger.info(f"Saved comparison report to {output_path}")
        return output_path


def load_test_reports(results_dir: Path) -> List[Dict[str, Any]]:
    """
    Load all test report JSON files from a directory.

    Args:
        results_dir: Directory containing test result JSON files

    Returns:
        List of report dictionaries
    """
    results_dir = Path(results_dir)
    if not results_dir.exists():
        raise FileNotFoundError(f"Results directory not found: {results_dir}")

    reports = []
    for json_file in results_dir.glob("rag_test_*.json"):
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                report = json.load(f)
                reports.append(report)
                logger.info(f"Loaded report: {json_file.name}")
        except Exception as e:
            logger.warning(f"Failed to load {json_file}: {e}")

    return reports
