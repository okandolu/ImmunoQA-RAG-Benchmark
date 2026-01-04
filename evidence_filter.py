"""
Evidence Filtering Module for RAG Pipeline.

This module implements relevance filtering for retrieved passages, removing
irrelevant chunks before passing them to the LLM for answer generation.

Filtering approaches:
1. LLM-based filtering (most accurate, slower)
2. Cross-encoder reranking (balanced)
3. Embedding similarity threshold (fastest)
"""

import os
import re
from typing import List, Optional
from dataclasses import dataclass

from llama_index.core.schema import NodeWithScore
from llama_index.llms.openai import OpenAI
import config


@dataclass
class FilteredResult:
    """Result of evidence filtering."""
    original_nodes: List[NodeWithScore]
    filtered_nodes: List[NodeWithScore]
    relevance_scores: List[float]
    num_filtered_out: int


class EvidenceFilter:
    """Filter retrieved passages based on relevance to the query."""

    def __init__(self, method: str = "llm", threshold: float = 0.5):
        """
        Initialize the evidence filter.

        Args:
            method: Filtering method ('llm', 'cross_encoder', 'embedding_threshold')
            threshold: Relevance threshold (0.0 to 1.0)
        """
        self.method = method
        self.threshold = threshold

        # Initialize LLM if using LLM-based filtering
        if method == "llm":
            self._init_llm()

        # Initialize cross-encoder if using that method
        elif method == "cross_encoder":
            self._init_cross_encoder()

    def _init_llm(self):
        """Initialize LLM for relevance scoring."""
        if config.LLM_TYPE == "deepseek":
            from deepseek_llm import DeepSeekLLM
            self.llm = DeepSeekLLM(
                model=config.LLM_MODEL,
                temperature=0.0,
                api_key=config.DEEPSEEK_API_KEY,
                api_base=config.DEEPSEEK_BASE_URL
            )
        elif config.LLM_TYPE == "openrouter":
            self.llm = OpenAI(
                model=config.LLM_MODEL,
                temperature=0.0,
                api_key=config.OPENROUTER_API_KEY,
                base_url=config.OPENROUTER_BASE_URL
            )
        else:
            os.environ["OPENAI_API_KEY"] = config.OPENAI_API_KEY
            self.llm = OpenAI(model=config.LLM_MODEL, temperature=0.0)

    def _init_cross_encoder(self):
        """Initialize cross-encoder model for reranking."""
        try:
            from sentence_transformers import CrossEncoder
            # Using a medical-domain cross-encoder if available, else general purpose
            self.cross_encoder = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
            print("✓ Loaded cross-encoder model for reranking")
        except ImportError:
            print("⚠ sentence-transformers not installed. Install with: pip install sentence-transformers")
            print("  Falling back to embedding threshold method")
            self.method = "embedding_threshold"

    def filter_nodes(
        self,
        query: str,
        nodes: List[NodeWithScore],
        max_nodes: Optional[int] = None
    ) -> FilteredResult:
        """
        Filter retrieved nodes based on relevance to query.

        Args:
            query: The user's question
            nodes: Retrieved nodes with scores
            max_nodes: Maximum number of nodes to keep (None = use threshold only)

        Returns:
            FilteredResult with filtered nodes and metadata
        """
        if not nodes:
            return FilteredResult(
                original_nodes=[],
                filtered_nodes=[],
                relevance_scores=[],
                num_filtered_out=0
            )

        # Filter out obviously noisy/garbled chunks before relevance scoring
        nodes_for_scoring = self._prefilter_noisy_nodes(nodes)

        # Score each node for relevance
        if self.method == "llm":
            relevance_scores = self._score_with_llm(query, nodes_for_scoring)
        elif self.method == "cross_encoder":
            relevance_scores = self._score_with_cross_encoder(query, nodes_for_scoring)
        else:  # embedding_threshold
            relevance_scores = self._score_with_embeddings(nodes_for_scoring)

        # Filter based on threshold
        filtered_pairs = [
            (node, score) for node, score in zip(nodes_for_scoring, relevance_scores)
            if score >= self.threshold
        ]

        # Sort by relevance score (descending)
        filtered_pairs.sort(key=lambda x: x[1], reverse=True)

        # Limit to max_nodes if specified
        if max_nodes is not None:
            filtered_pairs = filtered_pairs[:max_nodes]

        # Extract filtered nodes
        filtered_nodes = [pair[0] for pair in filtered_pairs]
        kept_scores = [pair[1] for pair in filtered_pairs]

        return FilteredResult(
            original_nodes=nodes,
            filtered_nodes=filtered_nodes,
            relevance_scores=kept_scores,
            num_filtered_out=len(nodes) - len(filtered_nodes)
        )

    def _prefilter_noisy_nodes(self, nodes: List[NodeWithScore]) -> List[NodeWithScore]:
        """Remove chunks that look like chunking artifacts or structural noise."""
        if not config.EVIDENCE_FILTER_REMOVE_NOISY:
            return nodes

        noise_scores = []
        clean_nodes = []

        for node in nodes:
            text = node.node.get_content()
            score = self._noise_score(text)
            noise_scores.append(score)
            if score < config.EVIDENCE_FILTER_NOISE_SCORE_THRESHOLD:
                clean_nodes.append(node)

        if clean_nodes:
            return clean_nodes

        # If everything looks noisy, keep the least-noisy nodes to avoid empty results
        min_score = min(noise_scores) if noise_scores else 0
        return [node for node, score in zip(nodes, noise_scores) if score == min_score]

    def _noise_score(self, text: str) -> int:
        """Heuristic score for chunking artifacts; higher means more likely noisy."""
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            return config.EVIDENCE_FILTER_NOISE_SCORE_THRESHOLD

        heading_count = 0
        short_lines = 0
        page_number_lines = 0

        for line in lines:
            if self._looks_like_heading(line):
                heading_count += 1
            if len(line) <= 40:
                short_lines += 1
            if re.search(r'\b\d{3,4}\b', line) and len(line) <= 40:
                page_number_lines += 1

        hyphen_breaks = len(re.findall(r'[A-Za-z]\s-\s[A-Za-z]', text))
        short_ratio = short_lines / len(lines)
        upper_text = text.upper()

        score = 0
        if heading_count >= 2:
            score += 2
        if heading_count >= 4:
            score += 1
        if hyphen_breaks >= 3:
            score += 1
        if short_ratio > 0.6 and len(lines) >= 6:
            score += 1
        if page_number_lines >= 2:
            score += 1
        if "ANSWERS" in upper_text and "CHAPTER" in upper_text:
            score += 1
        if "SECTION" in upper_text and "CHAPTER" in upper_text:
            score += 1

        return score

    def _looks_like_heading(self, line: str) -> bool:
        """Detects headings or page headers common in textbooks."""
        if re.match(r'^(section|chapter|table|fig\.?|figure|appendix|answers)\b', line, re.IGNORECASE):
            return True

        letters = [c for c in line if c.isalpha()]
        if len(letters) >= 6:
            upper_ratio = sum(1 for c in letters if c.isupper()) / len(letters)
            if upper_ratio >= 0.7 and len(line) <= 80:
                return True

        return False

    def _score_with_llm(self, query: str, nodes: List[NodeWithScore]) -> List[float]:
        """Score nodes using LLM-based relevance judgment."""
        scores = []

        for node in nodes:
            # Create relevance checking prompt
            prompt = f"""You are evaluating the relevance of a passage to a medical question.

Question: {query}

Passage:
{node.node.get_content()[:1000]}

Is this passage relevant for answering the question? Rate relevance from 0.0 (completely irrelevant) to 1.0 (highly relevant).
Consider:
- Does it contain information that could help answer the question?
- Is it about the same medical topic?
- Would a doctor use this passage to answer the question?

Respond with ONLY a number between 0.0 and 1.0.
Relevance score: """

            try:
                response = self.llm.complete(prompt)
                # Extract numeric score
                score_text = str(response).strip()
                # Try to parse as float
                score = float(score_text.split()[0])  # Take first number if multiple words
                # Clamp to [0, 1]
                score = max(0.0, min(1.0, score))
            except Exception as e:
                print(f"⚠ Error scoring with LLM: {e}. Using 0.5 as default.")
                score = 0.5

            scores.append(score)

        return scores

    def _score_with_cross_encoder(self, query: str, nodes: List[NodeWithScore]) -> List[float]:
        """Score nodes using cross-encoder reranking."""
        # Prepare pairs for cross-encoder
        pairs = [[query, node.node.get_content()[:512]] for node in nodes]

        # Get relevance scores
        raw_scores = self.cross_encoder.predict(pairs)

        # Normalize scores to [0, 1] using sigmoid
        import numpy as np
        scores = 1 / (1 + np.exp(-np.array(raw_scores)))

        return scores.tolist()

    def _score_with_embeddings(self, nodes: List[NodeWithScore]) -> List[float]:
        """Use existing embedding similarity scores."""
        # Extract scores from nodes (these are already similarity scores)
        scores = []
        for node in nodes:
            # Get the score, default to 0.5 if not available
            score = node.score if node.score is not None else 0.5
            scores.append(score)

        # Normalize if needed (ensure in [0, 1] range)
        max_score = max(scores) if scores else 1.0
        if max_score > 1.0:
            scores = [s / max_score for s in scores]

        return scores


class AdaptiveFilter(EvidenceFilter):
    """
    Adaptive filter that adjusts threshold based on retrieval confidence.

    If top-scoring passages have high confidence, use stricter threshold.
    If all passages have low scores, use more lenient threshold.
    """

    def filter_nodes(
        self,
        query: str,
        nodes: List[NodeWithScore],
        max_nodes: Optional[int] = None
    ) -> FilteredResult:
        """Filter with adaptive threshold."""
        if not nodes:
            return FilteredResult([], [], [], 0)

        nodes_for_scoring = self._prefilter_noisy_nodes(nodes)

        # Get base scores
        if self.method == "llm":
            relevance_scores = self._score_with_llm(query, nodes_for_scoring)
        elif self.method == "cross_encoder":
            relevance_scores = self._score_with_cross_encoder(query, nodes_for_scoring)
        else:
            relevance_scores = self._score_with_embeddings(nodes_for_scoring)

        # Adapt threshold based on score distribution
        import statistics
        if len(relevance_scores) > 1:
            mean_score = statistics.mean(relevance_scores)
            max_score = max(relevance_scores)

            # If top score is high, be stricter
            if max_score > 0.8:
                adaptive_threshold = max(self.threshold, 0.6)
            # If all scores are low, be more lenient
            elif mean_score < 0.4:
                adaptive_threshold = min(self.threshold, 0.3)
            else:
                adaptive_threshold = self.threshold
        else:
            adaptive_threshold = self.threshold

        # Filter based on adaptive threshold
        filtered_pairs = [
            (node, score) for node, score in zip(nodes_for_scoring, relevance_scores)
            if score >= adaptive_threshold
        ]

        # Ensure we keep at least the top node if nothing passes threshold
        if not filtered_pairs and nodes_for_scoring:
            best_idx = relevance_scores.index(max(relevance_scores))
            filtered_pairs = [(nodes_for_scoring[best_idx], relevance_scores[best_idx])]

        # Sort by score
        filtered_pairs.sort(key=lambda x: x[1], reverse=True)

        # Limit to max_nodes
        if max_nodes is not None:
            filtered_pairs = filtered_pairs[:max_nodes]

        filtered_nodes = [pair[0] for pair in filtered_pairs]
        kept_scores = [pair[1] for pair in filtered_pairs]

        return FilteredResult(
            original_nodes=nodes,
            filtered_nodes=filtered_nodes,
            relevance_scores=kept_scores,
            num_filtered_out=len(nodes) - len(filtered_nodes)
        )


def create_evidence_filter(method: Optional[str] = None, threshold: Optional[float] = None, adaptive: bool = False):
    """
    Factory function to create an evidence filter.

    Args:
        method: Filtering method (None = use config)
        threshold: Relevance threshold (None = use config)
        adaptive: Use adaptive thresholding

    Returns:
        EvidenceFilter or AdaptiveFilter instance
    """
    method = method or config.EVIDENCE_FILTER_METHOD
    threshold = threshold or config.EVIDENCE_FILTER_THRESHOLD

    if adaptive:
        return AdaptiveFilter(method=method, threshold=threshold)
    else:
        return EvidenceFilter(method=method, threshold=threshold)
