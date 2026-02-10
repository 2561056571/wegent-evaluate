"""
RAGAS evaluator for RAG test evaluation.

Reuses the existing RAGAS configuration from the main project.
"""

import time
from typing import Any, Dict, List, Optional

import structlog
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    Faithfulness,
    LLMContextPrecisionWithoutReference,
    ResponseRelevancy,
)

from app.core.config import settings

logger = structlog.get_logger(__name__)


class RAGTestEvaluator:
    """
    RAGAS evaluator for RAG test evaluation.

    Reuses existing RAGAS LLM and embedding configurations.
    """

    def __init__(
        self,
        llm_model: Optional[str] = None,
        llm_api_key: Optional[str] = None,
        llm_base_url: Optional[str] = None,
        embedding_model: Optional[str] = None,
        embedding_api_key: Optional[str] = None,
        embedding_base_url: Optional[str] = None,
    ):
        """
        Initialize the evaluator with optional custom configurations.

        Args:
            llm_model: LLM model name (default: from settings)
            llm_api_key: LLM API key (default: from settings)
            llm_base_url: LLM API base URL (default: from settings)
            embedding_model: Embedding model name (default: from settings)
            embedding_api_key: Embedding API key (default: from settings)
            embedding_base_url: Embedding API base URL (default: from settings)
        """
        # LLM configuration - reuse from settings if not provided
        self.llm_model = llm_model or settings.RAGAS_LLM_MODEL
        self.llm_api_key = llm_api_key or settings.RAGAS_LLM_API_KEY
        self.llm_base_url = llm_base_url or settings.RAGAS_LLM_BASE_URL

        # Embedding configuration - reuse from settings if not provided
        self.embedding_model = embedding_model or settings.RAGAS_EMBEDDING_MODEL
        self.embedding_api_key = embedding_api_key or settings.RAGAS_EMBEDDING_API_KEY
        self.embedding_base_url = embedding_base_url or settings.RAGAS_EMBEDDING_BASE_URL

        self._llm = None
        self._embeddings = None

    @property
    def llm(self) -> LangchainLLMWrapper:
        """Get or create LLM instance."""
        if self._llm is None:
            base_llm = ChatOpenAI(
                model=self.llm_model,
                api_key=self.llm_api_key,
                base_url=self.llm_base_url,
                temperature=0,
            )
            self._llm = LangchainLLMWrapper(base_llm)
            logger.info(
                f"Initialized RAGAS LLM",
                model=self.llm_model,
            )
        return self._llm

    @property
    def embeddings(self) -> LangchainEmbeddingsWrapper:
        """Get or create embeddings instance."""
        if self._embeddings is None:
            base_embeddings = OpenAIEmbeddings(
                model=self.embedding_model,
                api_key=self.embedding_api_key,
                base_url=self.embedding_base_url,
            )
            self._embeddings = LangchainEmbeddingsWrapper(base_embeddings)
            logger.info(
                f"Initialized RAGAS embeddings",
                model=self.embedding_model,
            )
        return self._embeddings

    def evaluate_single(
        self,
        question: str,
        answer: str,
        contexts: List[str],
    ) -> Dict[str, Any]:
        """
        Evaluate a single RAG response using RAGAS metrics.

        Args:
            question: The user's question
            answer: The generated answer
            contexts: List of retrieved context texts

        Returns:
            Dictionary containing:
            - faithfulness: How faithful the answer is to the context
            - answer_relevancy: How relevant the answer is to the question
            - context_precision: Quality of the retrieved context
            - overall_score: Average of all scores
            - duration_ms: Evaluation duration
        """
        start_time = time.time()

        try:
            # Create RAGAS sample
            sample = SingleTurnSample(
                user_input=question,
                response=answer,
                retrieved_contexts=contexts,
            )

            # Create dataset
            dataset = EvaluationDataset(samples=[sample])

            # Define metrics
            metrics = [
                Faithfulness(llm=self.llm),
                ResponseRelevancy(llm=self.llm, embeddings=self.embeddings),
                LLMContextPrecisionWithoutReference(llm=self.llm),
            ]

            # Run evaluation
            result = evaluate(
                dataset=dataset,
                metrics=metrics,
            )

            # Extract scores
            result_df = result.to_pandas()
            row = result_df.iloc[0]

            faithfulness = self._safe_float(row.get("faithfulness"))
            answer_relevancy = self._safe_float(row.get("answer_relevancy"))
            context_precision = self._safe_float(
                row.get("llm_context_precision_without_reference")
            )

            # Calculate overall score
            scores = [s for s in [faithfulness, answer_relevancy, context_precision] if s is not None]
            overall_score = sum(scores) / len(scores) if scores else None

            duration_ms = int((time.time() - start_time) * 1000)

            return {
                "faithfulness": faithfulness,
                "answer_relevancy": answer_relevancy,
                "context_precision": context_precision,
                "overall_score": overall_score,
                "duration_ms": duration_ms,
            }

        except Exception as e:
            logger.exception("RAGAS evaluation failed", error=str(e))
            duration_ms = int((time.time() - start_time) * 1000)
            return {
                "faithfulness": None,
                "answer_relevancy": None,
                "context_precision": None,
                "overall_score": None,
                "duration_ms": duration_ms,
                "error": str(e),
            }

    def _safe_float(self, value) -> Optional[float]:
        """Safely convert value to float."""
        if value is None:
            return None
        try:
            import math

            f = float(value)
            if math.isnan(f) or math.isinf(f):
                return None
            return f
        except (ValueError, TypeError):
            return None
