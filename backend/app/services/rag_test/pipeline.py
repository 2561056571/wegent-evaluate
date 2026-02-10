"""
RAG Test Pipeline orchestration.

Coordinates the complete testing pipeline:
1. Document conversion to Markdown
2. Markdown splitting into chunks
3. Embedding generation and indexing
4. Query processing and retrieval
5. Answer generation
6. RAGAS evaluation
"""

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import structlog

from app.services.rag_test.config import RAGTestConfig, SplitterConfig
from app.services.rag_test.converters import get_converter
from app.services.rag_test.converters.base import BaseConverter, ConversionResult
from app.services.rag_test.embeddings.qwen_embedding import QwenEmbedding
from app.services.rag_test.evaluation.ragas_evaluator import RAGTestEvaluator
from app.services.rag_test.llm.glm_client import GLMClient
from app.services.rag_test.output import TestReport, TestResult
from app.services.rag_test.retrieval.retriever import Retriever
from app.services.rag_test.splitters import get_splitter
from app.services.rag_test.splitters.base import BaseSplitter, Chunk
from app.services.rag_test.utils import (
    ensure_directory,
    get_temp_directory,
    get_timestamp,
    load_queries_from_file,
)
from app.services.rag_test.vectorstore.faiss_store import FAISSStore

logger = structlog.get_logger(__name__)


class RAGTestPipeline:
    """
    Complete RAG testing pipeline.

    Orchestrates document conversion, splitting, indexing, retrieval,
    generation, and evaluation.
    """

    def __init__(self, config: RAGTestConfig):
        """
        Initialize the pipeline with configuration.

        Args:
            config: Pipeline configuration
        """
        self.config = config
        self.converter: Optional[BaseConverter] = None
        self.splitter: Optional[BaseSplitter] = None
        self.embedding_client: Optional[QwenEmbedding] = None
        self.vectorstore: Optional[FAISSStore] = None
        self.llm_client: Optional[GLMClient] = None
        self.retriever: Optional[Retriever] = None
        self.evaluator: Optional[RAGTestEvaluator] = None

        # Progress callback for UI updates
        self._progress_callback: Optional[Callable[[str, int, int], None]] = None

    def set_progress_callback(
        self, callback: Callable[[str, int, int], None]
    ):
        """Set a progress callback function(stage, current, total)."""
        self._progress_callback = callback

    def _report_progress(self, stage: str, current: int, total: int):
        """Report progress through callback if set."""
        if self._progress_callback:
            self._progress_callback(stage, current, total)

    def _init_components(
        self,
        converter_name: str,
        splitter_name: str,
        chunk_size: int = 1024,
        chunk_overlap: int = 50,
    ):
        """Initialize pipeline components."""
        logger.info(
            f"Initializing pipeline components",
            converter=converter_name,
            splitter=splitter_name,
        )

        # Initialize converter
        self.converter = get_converter(converter_name)

        # Initialize splitter
        self.splitter = get_splitter(
            splitter_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        # Initialize embedding client
        self.embedding_client = QwenEmbedding(
            model=self.config.embedding.model,
            api_key=self.config.embedding.api_key,
            base_url=self.config.embedding.base_url,
        )

        # Initialize vector store
        self.vectorstore = FAISSStore()

        # Initialize LLM client
        self.llm_client = GLMClient(
            api_key=self.config.llm.glm_api_key,
            base_url=self.config.llm.glm_base_url,
            model=self.config.llm.glm_model,
        )

        # Initialize evaluator
        self.evaluator = RAGTestEvaluator(
            llm_model=self.config.llm.ragas_model,
            llm_api_key=self.config.llm.ragas_api_key,
            llm_base_url=self.config.llm.ragas_base_url,
        )

    def convert_documents(
        self,
        converter_name: str,
        source_dir: Path,
        output_dir: Path,
    ) -> Tuple[List[ConversionResult], int, int]:
        """
        Convert documents to Markdown.

        Args:
            converter_name: Name of the converter to use
            source_dir: Source directory containing documents
            output_dir: Output directory for Markdown files

        Returns:
            Tuple of (results, success_count, failure_count)
        """
        converter = get_converter(converter_name)
        logger.info(
            f"Converting documents",
            converter=converter_name,
            source_dir=str(source_dir),
        )

        results, success, failure = converter.convert_directory(
            source_dir=Path(source_dir),
            output_dir=Path(output_dir),
            recursive=True,
        )

        logger.info(
            f"Conversion complete",
            success=success,
            failure=failure,
        )

        return results, success, failure

    def split_and_index(
        self,
        splitter_name: str,
        markdown_dir: Path,
        index_dir: Path,
        chunk_size: int = 1024,
        chunk_overlap: int = 50,
    ) -> Tuple[List[Chunk], Path]:
        """
        Split Markdown files and build vector index.

        Args:
            splitter_name: Name of the splitter to use
            markdown_dir: Directory containing Markdown files
            index_dir: Directory to save the index
            chunk_size: Maximum chunk size
            chunk_overlap: Chunk overlap

        Returns:
            Tuple of (chunks, index_path)
        """
        markdown_dir = Path(markdown_dir)
        index_dir = ensure_directory(index_dir)

        # Get all markdown files
        md_files = list(markdown_dir.glob("**/*.md"))
        logger.info(f"Found {len(md_files)} Markdown files to split")

        # Initialize splitter
        splitter = get_splitter(splitter_name, chunk_size, chunk_overlap)

        # Split files
        all_chunks = []
        for i, md_file in enumerate(md_files):
            self._report_progress("splitting", i + 1, len(md_files))
            try:
                chunks = splitter.split_file(md_file)
                all_chunks.extend(chunks)
            except Exception as e:
                logger.warning(f"Failed to split {md_file}: {e}")

        logger.info(f"Created {len(all_chunks)} chunks")

        if not all_chunks:
            raise ValueError("No chunks created from Markdown files")

        # Initialize embedding client
        if self.embedding_client is None:
            self.embedding_client = QwenEmbedding()

        # Generate embeddings
        logger.info("Generating embeddings...")
        texts = [chunk.content for chunk in all_chunks]
        embeddings = []
        batch_size = 32

        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            self._report_progress("embedding", i + len(batch), len(texts))
            batch_embeddings = self.embedding_client.embed_batch(batch)
            embeddings.extend(batch_embeddings)

        # Build index
        logger.info("Building FAISS index...")
        vectorstore = FAISSStore(dimension=len(embeddings[0]))
        vectorstore.build_index(all_chunks, embeddings)

        # Save index
        vectorstore.save(index_dir)

        return all_chunks, index_dir

    def evaluate_queries(
        self,
        index_path: Path,
        queries_file: Path,
        output_file: Path,
        converter_name: str = "unknown",
        splitter_name: str = "unknown",
        chunk_size: int = 1024,
        chunk_overlap: int = 50,
    ) -> TestReport:
        """
        Run evaluation on queries using a pre-built index.

        Args:
            index_path: Path to the FAISS index
            queries_file: Path to the queries file
            output_file: Path to save results
            converter_name: Converter name for report
            splitter_name: Splitter name for report
            chunk_size: Chunk size used
            chunk_overlap: Chunk overlap used

        Returns:
            TestReport with evaluation results
        """
        # Load index
        vectorstore = FAISSStore()
        vectorstore.load(index_path)

        # Initialize components if not already done
        if self.embedding_client is None:
            self.embedding_client = QwenEmbedding()
        if self.llm_client is None:
            self.llm_client = GLMClient()
        if self.evaluator is None:
            self.evaluator = RAGTestEvaluator()

        # Create retriever
        retriever = Retriever(
            embedding_client=self.embedding_client,
            vectorstore=vectorstore,
            top_k=self.config.retrieval.top_k,
        )

        # Load queries
        queries = load_queries_from_file(queries_file)
        logger.info(f"Loaded {len(queries)} queries")

        # Create report
        report = TestReport(
            test_id=f"test_{get_timestamp()}",
            converter=converter_name,
            splitter=splitter_name,
            splitter_config={
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
            },
            embedding_model=self.config.embedding.model,
            llm_model=self.config.llm.glm_model,
            top_k=self.config.retrieval.top_k,
            source_directory=self.config.source_directory,
        )

        # Set statistics
        stats = vectorstore.get_stats()
        report.set_statistics(
            total_source_files=stats["num_chunks"],
            total_markdown_files=stats["num_chunks"],
            total_chunks=stats["num_chunks"],
        )

        # Process each query
        for idx, query in enumerate(queries):
            self._report_progress("evaluating", idx + 1, len(queries))

            try:
                result = self._process_single_query(
                    query=query,
                    query_id=idx + 1,
                    retriever=retriever,
                )
                report.add_result(result)
            except Exception as e:
                logger.exception(f"Failed to process query {idx + 1}", error=str(e))

        # Save report
        output_path = report.save(Path(output_file).parent)
        logger.info(f"Evaluation complete, results saved to {output_path}")

        return report

    def run_full_test(
        self,
        converter_name: str,
        splitter_name: str,
        chunk_size: int = 1024,
        chunk_overlap: int = 50,
    ) -> TestReport:
        """
        Run a complete test with specified converter and splitter.

        Args:
            converter_name: Converter to use
            splitter_name: Splitter to use
            chunk_size: Chunk size
            chunk_overlap: Chunk overlap

        Returns:
            TestReport with complete results
        """
        logger.info(
            f"Starting full test",
            converter=converter_name,
            splitter=splitter_name,
        )

        # Initialize components
        self._init_components(
            converter_name=converter_name,
            splitter_name=splitter_name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        # Setup directories
        source_dir = Path(self.config.source_directory)
        output_dir = ensure_directory(Path(self.config.output_directory))
        temp_dir = get_temp_directory()
        md_output_dir = temp_dir / f"markdown_{converter_name}"
        index_dir = temp_dir / f"index_{converter_name}_{splitter_name}"

        # Step 1: Convert documents
        self._report_progress("converting", 0, 1)
        conversion_results, conv_success, conv_failure = self.converter.convert_directory(
            source_dir=source_dir,
            output_dir=md_output_dir,
            recursive=True,
        )
        self._report_progress("converting", 1, 1)

        # Step 2: Split and index
        all_chunks, index_path = self.split_and_index(
            splitter_name=splitter_name,
            markdown_dir=md_output_dir,
            index_dir=index_dir,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        # Create retriever
        self.vectorstore.load(index_path)
        self.retriever = Retriever(
            embedding_client=self.embedding_client,
            vectorstore=self.vectorstore,
            top_k=self.config.retrieval.top_k,
        )

        # Load queries
        queries = load_queries_from_file(Path(self.config.queries_file))

        # Create report
        report = TestReport(
            test_id=f"test_{get_timestamp()}",
            converter=converter_name,
            splitter=splitter_name,
            splitter_config={
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
            },
            embedding_model=self.config.embedding.model,
            llm_model=self.config.llm.glm_model,
            top_k=self.config.retrieval.top_k,
            source_directory=str(source_dir),
        )

        report.set_statistics(
            total_source_files=conv_success + conv_failure,
            total_markdown_files=conv_success,
            total_chunks=len(all_chunks),
        )

        # Step 3: Process queries
        for idx, query in enumerate(queries):
            self._report_progress("evaluating", idx + 1, len(queries))

            try:
                result = self._process_single_query(
                    query=query,
                    query_id=idx + 1,
                    retriever=self.retriever,
                )
                report.add_result(result)
            except Exception as e:
                logger.exception(f"Failed to process query {idx + 1}", error=str(e))

        # Save report
        report.save(output_dir)

        logger.info(
            f"Test complete",
            converter=converter_name,
            splitter=splitter_name,
            total_queries=len(queries),
        )

        return report

    def _process_single_query(
        self,
        query: str,
        query_id: int,
        retriever: Retriever,
    ) -> TestResult:
        """
        Process a single query through the RAG pipeline.

        Args:
            query: Original query
            query_id: Query ID
            retriever: Retriever instance

        Returns:
            TestResult with evaluation scores
        """
        logger.debug(f"Processing query {query_id}", query_preview=query[:50])

        # Step 1: Query rewriting
        rewritten_query = self.llm_client.rewrite_query(query)

        # Step 2: Retrieval
        retrieved = retriever.retrieve(rewritten_query)

        # Format retrieved chunks
        retrieved_chunks = []
        contexts = []
        for chunk, score in retrieved:
            retrieved_chunks.append({
                "chunk_id": chunk.chunk_id,
                "content": chunk.content,
                "source_file": chunk.source_file,
                "metadata": chunk.metadata,
                "similarity_score": round(score, 4),
            })
            contexts.append(chunk.content)

        # Step 3: Answer generation
        answer = self.llm_client.generate_answer(rewritten_query, contexts)

        # Step 4: RAGAS evaluation
        ragas_scores = self.evaluator.evaluate_single(
            question=rewritten_query,
            answer=answer,
            contexts=contexts,
        )

        return TestResult(
            query_id=query_id,
            original_query=query,
            rewritten_query=rewritten_query,
            retrieved_chunks=retrieved_chunks,
            generated_answer=answer,
            ragas_scores=ragas_scores,
        )
