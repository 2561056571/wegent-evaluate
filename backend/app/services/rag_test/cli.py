"""
CLI interface for RAG Pipeline Testing and Evaluation.

Usage:
    python -m app.services.rag_test.cli <command> [options]

Commands:
    convert   - Convert documents to Markdown
    index     - Split and index Markdown files
    evaluate  - Run evaluation on queries
    run       - Run complete test pipeline
    compare   - Run comparison tests across all combinations
    report    - Generate comparison report
"""

import json
import sys
from pathlib import Path
from typing import List, Optional

import structlog
import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

from app.services.rag_test.config import (
    AVAILABLE_CONVERTERS,
    AVAILABLE_SPLITTERS,
    RAGTestConfig,
    SplitterConfig,
)
from app.services.rag_test.converters import get_converter
from app.services.rag_test.output import ComparisonReport, TestReport, load_test_reports
from app.services.rag_test.pipeline import RAGTestPipeline
from app.services.rag_test.splitters import get_splitter
from app.services.rag_test.utils import ensure_directory, get_timestamp

logger = structlog.get_logger(__name__)

app = typer.Typer(
    name="rag_test",
    help="RAG Pipeline Testing and Evaluation Tool",
    add_completion=False,
)
console = Console()


def create_progress() -> Progress:
    """Create a Rich progress bar."""
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        console=console,
    )


@app.command()
def convert(
    source_dir: Path = typer.Option(
        ..., "--source-dir", "-s", help="Source documents directory"
    ),
    converter: str = typer.Option(
        "docling",
        "--converter",
        "-c",
        help=f"Converter: {', '.join(AVAILABLE_CONVERTERS)}",
    ),
    output_dir: Path = typer.Option(
        ..., "--output-dir", "-o", help="Output directory for Markdown files"
    ),
):
    """Convert documents to Markdown format."""
    console.print(f"\n[bold blue]RAG Test: Document Conversion[/bold blue]")
    console.print(f"Converter: [cyan]{converter}[/cyan]")
    console.print(f"Source: [cyan]{source_dir}[/cyan]")
    console.print(f"Output: [cyan]{output_dir}[/cyan]\n")

    if converter not in AVAILABLE_CONVERTERS:
        console.print(
            f"[red]Error: Unknown converter '{converter}'. "
            f"Available: {', '.join(AVAILABLE_CONVERTERS)}[/red]"
        )
        raise typer.Exit(1)

    try:
        conv = get_converter(converter)

        with create_progress() as progress:
            task = progress.add_task("[cyan]Converting documents...", total=None)

            results, success, failure = conv.convert_directory(
                source_dir=source_dir,
                output_dir=output_dir,
                recursive=True,
            )

            progress.update(task, completed=True)

        console.print(f"\n[green]Conversion complete![/green]")
        console.print(f"  Success: [green]{success}[/green]")
        console.print(f"  Failed: [red]{failure}[/red]")
        console.print(f"  Output: [cyan]{output_dir}[/cyan]")

    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def index(
    markdown_dir: Path = typer.Option(
        ..., "--markdown-dir", "-m", help="Markdown files directory"
    ),
    splitter: str = typer.Option(
        "langchain",
        "--splitter",
        "-sp",
        help=f"Splitter: {', '.join(AVAILABLE_SPLITTERS)}",
    ),
    chunk_size: int = typer.Option(1024, "--chunk-size", help="Chunk size"),
    chunk_overlap: int = typer.Option(50, "--chunk-overlap", help="Chunk overlap"),
    output_index: Path = typer.Option(
        ..., "--output-index", "-o", help="Output index directory"
    ),
):
    """Split Markdown files and build vector index."""
    console.print(f"\n[bold blue]RAG Test: Indexing[/bold blue]")
    console.print(f"Splitter: [cyan]{splitter}[/cyan]")
    console.print(f"Chunk size: [cyan]{chunk_size}[/cyan]")
    console.print(f"Chunk overlap: [cyan]{chunk_overlap}[/cyan]\n")

    if splitter not in AVAILABLE_SPLITTERS:
        console.print(
            f"[red]Error: Unknown splitter '{splitter}'. "
            f"Available: {', '.join(AVAILABLE_SPLITTERS)}[/red]"
        )
        raise typer.Exit(1)

    try:
        # Create minimal config for pipeline
        config = RAGTestConfig(
            source_directory=str(markdown_dir),
            queries_file="",
            output_directory=str(output_index),
        )
        pipeline = RAGTestPipeline(config)

        with create_progress() as progress:
            # Track progress
            current_stage = {"name": "", "task": None}

            def progress_callback(stage: str, current: int, total: int):
                if current_stage["name"] != stage:
                    if current_stage["task"]:
                        progress.update(current_stage["task"], completed=total)
                    current_stage["name"] = stage
                    current_stage["task"] = progress.add_task(
                        f"[cyan]{stage.capitalize()}...", total=total
                    )
                progress.update(current_stage["task"], completed=current)

            pipeline.set_progress_callback(progress_callback)

            chunks, index_path = pipeline.split_and_index(
                splitter_name=splitter,
                markdown_dir=markdown_dir,
                index_dir=output_index,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

        console.print(f"\n[green]Indexing complete![/green]")
        console.print(f"  Total chunks: [cyan]{len(chunks)}[/cyan]")
        console.print(f"  Index saved to: [cyan]{index_path}[/cyan]")

    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def evaluate(
    index_path: Path = typer.Option(
        ..., "--index-path", "-i", help="FAISS index path"
    ),
    queries: Path = typer.Option(
        ..., "--queries", "-q", help="Queries file (txt, one per line)"
    ),
    output: Path = typer.Option(..., "--output", "-o", help="Output JSON file"),
    converter: str = typer.Option(
        "unknown", "--converter", "-c", help="Converter name for report"
    ),
    splitter: str = typer.Option(
        "unknown", "--splitter", "-sp", help="Splitter name for report"
    ),
):
    """Run evaluation on queries using pre-built index."""
    console.print(f"\n[bold blue]RAG Test: Evaluation[/bold blue]")
    console.print(f"Index: [cyan]{index_path}[/cyan]")
    console.print(f"Queries: [cyan]{queries}[/cyan]\n")

    try:
        config = RAGTestConfig(
            source_directory="",
            queries_file=str(queries),
            output_directory=str(output.parent),
        )
        pipeline = RAGTestPipeline(config)

        with create_progress() as progress:
            task = progress.add_task("[cyan]Evaluating queries...", total=None)

            def progress_callback(stage: str, current: int, total: int):
                progress.update(task, total=total, completed=current)

            pipeline.set_progress_callback(progress_callback)

            report = pipeline.evaluate_queries(
                index_path=index_path,
                queries_file=queries,
                output_file=output,
                converter_name=converter,
                splitter_name=splitter,
            )

        # Display summary
        summary = report.calculate_summary()
        console.print(f"\n[green]Evaluation complete![/green]")
        console.print(f"  Total queries: [cyan]{summary['total_queries']}[/cyan]")
        console.print(
            f"  Avg Faithfulness: [cyan]{summary['avg_faithfulness'] or 'N/A'}[/cyan]"
        )
        console.print(
            f"  Avg Answer Relevancy: [cyan]{summary['avg_answer_relevancy'] or 'N/A'}[/cyan]"
        )
        console.print(
            f"  Avg Context Precision: [cyan]{summary['avg_context_precision'] or 'N/A'}[/cyan]"
        )
        console.print(
            f"  Avg Overall Score: [cyan]{summary['avg_overall_score'] or 'N/A'}[/cyan]"
        )

    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        raise typer.Exit(1)


@app.command()
def run(
    source_dir: Path = typer.Option(
        ..., "--source-dir", "-s", help="Source documents directory"
    ),
    queries: Path = typer.Option(..., "--queries", "-q", help="Queries file"),
    converter: str = typer.Option("docling", "--converter", "-c"),
    splitter: str = typer.Option("langchain", "--splitter", "-sp"),
    chunk_size: int = typer.Option(1024, "--chunk-size"),
    chunk_overlap: int = typer.Option(50, "--chunk-overlap"),
    output: Path = typer.Option(
        ..., "--output", "-o", help="Output directory for results"
    ),
):
    """Run complete test pipeline."""
    console.print(f"\n[bold blue]RAG Test: Full Pipeline[/bold blue]")
    console.print(f"Converter: [cyan]{converter}[/cyan]")
    console.print(f"Splitter: [cyan]{splitter}[/cyan]")
    console.print(f"Chunk size: [cyan]{chunk_size}[/cyan]")
    console.print(f"Chunk overlap: [cyan]{chunk_overlap}[/cyan]\n")

    if converter not in AVAILABLE_CONVERTERS:
        console.print(f"[red]Error: Unknown converter '{converter}'[/red]")
        raise typer.Exit(1)

    if splitter not in AVAILABLE_SPLITTERS:
        console.print(f"[red]Error: Unknown splitter '{splitter}'[/red]")
        raise typer.Exit(1)

    try:
        config = RAGTestConfig(
            source_directory=str(source_dir),
            queries_file=str(queries),
            output_directory=str(output),
        )
        pipeline = RAGTestPipeline(config)

        with create_progress() as progress:
            tasks = {}

            def progress_callback(stage: str, current: int, total: int):
                if stage not in tasks:
                    tasks[stage] = progress.add_task(
                        f"[cyan]{stage.capitalize()}...", total=total
                    )
                progress.update(tasks[stage], completed=current, total=total)

            pipeline.set_progress_callback(progress_callback)

            report = pipeline.run_full_test(
                converter_name=converter,
                splitter_name=splitter,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )

        # Display results
        summary = report.calculate_summary()
        console.print(f"\n[green]Test complete![/green]")
        _print_summary_table(summary, converter, splitter)

    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        logger.exception("Pipeline failed", error=str(e))
        raise typer.Exit(1)


@app.command()
def compare(
    source_dir: Path = typer.Option(
        ..., "--source-dir", "-s", help="Source documents directory"
    ),
    queries: Path = typer.Option(..., "--queries", "-q", help="Queries file"),
    converters: Optional[List[str]] = typer.Option(
        None, "--converters", help="Converters to test (comma-separated or multiple flags)"
    ),
    splitters: Optional[List[str]] = typer.Option(
        None, "--splitters", help="Splitters to test (comma-separated or multiple flags)"
    ),
    chunk_size: int = typer.Option(1024, "--chunk-size"),
    chunk_overlap: int = typer.Option(50, "--chunk-overlap"),
    output_dir: Path = typer.Option(
        ..., "--output-dir", "-o", help="Output directory for results"
    ),
):
    """Run comparison tests across all converter+splitter combinations."""
    # Default to all converters and splitters if not specified
    conv_list = converters or AVAILABLE_CONVERTERS
    split_list = splitters or AVAILABLE_SPLITTERS

    total_tests = len(conv_list) * len(split_list)

    console.print(f"\n[bold blue]RAG Test: Comparison[/bold blue]")
    console.print(f"Converters: [cyan]{', '.join(conv_list)}[/cyan]")
    console.print(f"Splitters: [cyan]{', '.join(split_list)}[/cyan]")
    console.print(f"Total tests: [cyan]{total_tests}[/cyan]\n")

    ensure_directory(output_dir)
    reports = []

    with create_progress() as progress:
        main_task = progress.add_task(
            f"[bold blue]Running {total_tests} test combinations...",
            total=total_tests,
        )

        test_num = 0
        for conv in conv_list:
            for split in split_list:
                test_num += 1
                console.print(
                    f"\n[yellow]Test {test_num}/{total_tests}: {conv} + {split}[/yellow]"
                )

                try:
                    config = RAGTestConfig(
                        source_directory=str(source_dir),
                        queries_file=str(queries),
                        output_directory=str(output_dir),
                    )
                    pipeline = RAGTestPipeline(config)

                    report = pipeline.run_full_test(
                        converter_name=conv,
                        splitter_name=split,
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                    reports.append(report)

                    summary = report.calculate_summary()
                    console.print(
                        f"  [green]Overall: {summary['avg_overall_score'] or 'N/A'}[/green]"
                    )

                except Exception as e:
                    console.print(f"  [red]Failed: {e}[/red]")
                    logger.exception(f"Test {conv}+{split} failed", error=str(e))

                progress.update(main_task, advance=1)

    # Generate comparison report
    if reports:
        comparison = ComparisonReport(reports)
        report_path = output_dir / f"comparison_report_{get_timestamp()}.json"
        comparison.save(report_path)

        console.print(f"\n[green]All {total_tests} tests completed![/green]")
        console.print(f"Results saved to: [cyan]{output_dir}[/cyan]")
        console.print(f"Comparison report: [cyan]{report_path}[/cyan]")

        # Print comparison table
        _print_comparison_table(reports)
    else:
        console.print(f"\n[red]All tests failed![/red]")
        raise typer.Exit(1)


@app.command()
def report(
    results_dir: Path = typer.Option(
        ...,
        "--results-dir",
        "-r",
        help="Directory containing test result JSON files",
    ),
    output: Path = typer.Option(
        ..., "--output", "-o", help="Output comparison report JSON"
    ),
):
    """Generate comparison report from existing test results."""
    console.print(f"\n[bold blue]RAG Test: Generate Report[/bold blue]")
    console.print(f"Results directory: [cyan]{results_dir}[/cyan]\n")

    try:
        # Load existing reports
        report_data = load_test_reports(results_dir)

        if not report_data:
            console.print(f"[red]No test reports found in {results_dir}[/red]")
            raise typer.Exit(1)

        console.print(f"Found [cyan]{len(report_data)}[/cyan] test reports")

        # Create comparison data
        comparison = {
            "generated_time": get_timestamp(),
            "total_tests": len(report_data),
            "comparisons": [],
        }

        for data in report_data:
            summary = data.get("summary", {})
            comparison["comparisons"].append({
                "converter": data.get("test_config", {}).get("converter", "unknown"),
                "splitter": data.get("test_config", {}).get("splitter", "unknown"),
                "statistics": data.get("statistics", {}),
                "scores": {
                    "avg_faithfulness": summary.get("avg_faithfulness"),
                    "avg_answer_relevancy": summary.get("avg_answer_relevancy"),
                    "avg_context_precision": summary.get("avg_context_precision"),
                    "avg_overall_score": summary.get("avg_overall_score"),
                },
                "total_queries": summary.get("total_queries", 0),
            })

        # Sort by overall score
        comparison["comparisons"].sort(
            key=lambda x: x["scores"]["avg_overall_score"] or 0,
            reverse=True,
        )

        if comparison["comparisons"]:
            comparison["best_combination"] = comparison["comparisons"][0]

        # Save comparison report
        ensure_directory(output.parent)
        with open(output, "w", encoding="utf-8") as f:
            json.dump(comparison, f, ensure_ascii=False, indent=2)

        console.print(f"\n[green]Report generated![/green]")
        console.print(f"Saved to: [cyan]{output}[/cyan]")

        # Print table
        _print_comparison_data(comparison["comparisons"])

    except Exception as e:
        console.print(f"\n[red]Error: {e}[/red]")
        raise typer.Exit(1)


def _print_summary_table(summary: dict, converter: str, splitter: str):
    """Print a summary table."""
    table = Table(title="Test Results Summary")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")

    table.add_row("Converter", converter)
    table.add_row("Splitter", splitter)
    table.add_row("Total Queries", str(summary.get("total_queries", 0)))
    table.add_row(
        "Avg Faithfulness",
        f"{summary.get('avg_faithfulness', 'N/A'):.4f}"
        if summary.get("avg_faithfulness")
        else "N/A",
    )
    table.add_row(
        "Avg Answer Relevancy",
        f"{summary.get('avg_answer_relevancy', 'N/A'):.4f}"
        if summary.get("avg_answer_relevancy")
        else "N/A",
    )
    table.add_row(
        "Avg Context Precision",
        f"{summary.get('avg_context_precision', 'N/A'):.4f}"
        if summary.get("avg_context_precision")
        else "N/A",
    )
    table.add_row(
        "Avg Overall Score",
        f"{summary.get('avg_overall_score', 'N/A'):.4f}"
        if summary.get("avg_overall_score")
        else "N/A",
    )

    console.print(table)


def _print_comparison_table(reports: List[TestReport]):
    """Print a comparison table from test reports."""
    table = Table(title="Comparison Results")
    table.add_column("Converter", style="cyan")
    table.add_column("Splitter", style="cyan")
    table.add_column("Faithfulness", style="green")
    table.add_column("Relevancy", style="green")
    table.add_column("Precision", style="green")
    table.add_column("Overall", style="bold green")

    # Sort by overall score
    sorted_reports = sorted(
        reports,
        key=lambda r: r.calculate_summary().get("avg_overall_score") or 0,
        reverse=True,
    )

    for report in sorted_reports:
        summary = report.calculate_summary()
        table.add_row(
            report.converter,
            report.splitter,
            f"{summary.get('avg_faithfulness', 0):.4f}"
            if summary.get("avg_faithfulness")
            else "N/A",
            f"{summary.get('avg_answer_relevancy', 0):.4f}"
            if summary.get("avg_answer_relevancy")
            else "N/A",
            f"{summary.get('avg_context_precision', 0):.4f}"
            if summary.get("avg_context_precision")
            else "N/A",
            f"{summary.get('avg_overall_score', 0):.4f}"
            if summary.get("avg_overall_score")
            else "N/A",
        )

    console.print(table)


def _print_comparison_data(comparisons: List[dict]):
    """Print comparison data from loaded reports."""
    table = Table(title="Comparison Results")
    table.add_column("Rank", style="bold")
    table.add_column("Converter", style="cyan")
    table.add_column("Splitter", style="cyan")
    table.add_column("Faithfulness", style="green")
    table.add_column("Relevancy", style="green")
    table.add_column("Precision", style="green")
    table.add_column("Overall", style="bold green")

    for idx, comp in enumerate(comparisons, 1):
        scores = comp.get("scores", {})
        table.add_row(
            str(idx),
            comp.get("converter", "unknown"),
            comp.get("splitter", "unknown"),
            f"{scores.get('avg_faithfulness', 0):.4f}"
            if scores.get("avg_faithfulness")
            else "N/A",
            f"{scores.get('avg_answer_relevancy', 0):.4f}"
            if scores.get("avg_answer_relevancy")
            else "N/A",
            f"{scores.get('avg_context_precision', 0):.4f}"
            if scores.get("avg_context_precision")
            else "N/A",
            f"{scores.get('avg_overall_score', 0):.4f}"
            if scores.get("avg_overall_score")
            else "N/A",
        )

    console.print(table)


def main():
    """Main entry point."""
    app()


if __name__ == "__main__":
    main()
