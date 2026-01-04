"""
Custom retriever with evidence filtering for RAG pipeline.

Wraps standard LlamaIndex retrievers and adds relevance filtering
to remove irrelevant passages before LLM generation.
"""

from typing import List
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.core import VectorStoreIndex
from llama_index.core.query_engine import RetrieverQueryEngine

import config
from evidence_filter import create_evidence_filter


class FilteredRetriever(BaseRetriever):
    """
    Retriever that filters retrieved nodes based on relevance.

    Workflow:
    1. Retrieve top-k candidates using base retriever
    2. Score each candidate for relevance to query
    3. Filter out low-relevance candidates
    4. Return filtered set for LLM generation
    """

    def __init__(
        self,
        base_retriever: BaseRetriever,
        filter_method: str = None,
        filter_threshold: float = None,
        max_nodes: int = None,
        adaptive: bool = False,
        verbose: bool = False
    ):
        """
        Initialize filtered retriever.

        Args:
            base_retriever: Base retriever to wrap
            filter_method: Filtering method (None = use config)
            filter_threshold: Relevance threshold (None = use config)
            max_nodes: Max nodes after filtering (None = use config)
            adaptive: Use adaptive thresholding
            verbose: Print filtering statistics
        """
        super().__init__()
        self._base_retriever = base_retriever
        self._filter = create_evidence_filter(
            method=filter_method,
            threshold=filter_threshold,
            adaptive=adaptive
        )
        self._max_nodes = max_nodes if max_nodes is not None else config.EVIDENCE_FILTER_MAX_NODES
        self._verbose = verbose

    def _retrieve(self, query_bundle: QueryBundle) -> List[NodeWithScore]:
        """
        Retrieve and filter nodes.

        Args:
            query_bundle: Query with optional metadata

        Returns:
            Filtered list of relevant nodes
        """
        # Get initial retrieval results from base retriever
        initial_nodes = self._base_retriever.retrieve(query_bundle)

        if self._verbose:
            print(f"\n[Filtering] Retrieved {len(initial_nodes)} initial candidates")

        # Filter for relevance
        filter_result = self._filter.filter_nodes(
            query=query_bundle.query_str,
            nodes=initial_nodes,
            max_nodes=self._max_nodes
        )

        if self._verbose:
            print(f"[Filtering] Kept {len(filter_result.filtered_nodes)} nodes after filtering")
            print(f"[Filtering] Filtered out {filter_result.num_filtered_out} irrelevant nodes")
            if filter_result.relevance_scores:
                avg_score = sum(filter_result.relevance_scores) / len(filter_result.relevance_scores)
                print(f"[Filtering] Average relevance score: {avg_score:.3f}")

        return filter_result.filtered_nodes


def create_filtered_query_engine(
    index: VectorStoreIndex,
    similarity_top_k: int = None,
    filter_method: str = None,
    filter_threshold: float = None,
    max_nodes: int = None,
    adaptive: bool = None,
    verbose: bool = False,
    **kwargs
):
    """
    Create a query engine with evidence filtering.

    Args:
        index: Vector store index
        similarity_top_k: Number of candidates to retrieve initially
        filter_method: Filtering method
        filter_threshold: Relevance threshold
        max_nodes: Max nodes after filtering
        adaptive: Use adaptive thresholding
        verbose: Print filtering statistics
        **kwargs: Additional arguments for query engine

    Returns:
        Query engine with filtering enabled
    """
    # Use config defaults if not specified
    similarity_top_k = similarity_top_k if similarity_top_k is not None else config.TOP_K_RETRIEVAL
    filter_method = filter_method if filter_method is not None else config.EVIDENCE_FILTER_METHOD
    filter_threshold = filter_threshold if filter_threshold is not None else config.EVIDENCE_FILTER_THRESHOLD
    max_nodes = max_nodes if max_nodes is not None else config.EVIDENCE_FILTER_MAX_NODES
    adaptive = adaptive if adaptive is not None else config.EVIDENCE_FILTER_ADAPTIVE

    # Create base retriever
    base_retriever = index.as_retriever(similarity_top_k=similarity_top_k)

    # Wrap with filtering
    filtered_retriever = FilteredRetriever(
        base_retriever=base_retriever,
        filter_method=filter_method,
        filter_threshold=filter_threshold,
        max_nodes=max_nodes,
        adaptive=adaptive,
        verbose=verbose
    )

    # Create query engine with filtered retriever
    # Use RetrieverQueryEngine.from_args directly to avoid duplicate retriever argument
    query_engine = RetrieverQueryEngine.from_args(
        retriever=filtered_retriever,
        **kwargs
    )

    return query_engine
