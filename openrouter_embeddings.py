"""Custom embedding class for OpenRouter API (OpenAI-compatible)."""
from typing import Any, List
from llama_index.core.embeddings import BaseEmbedding
from openai import OpenAI


class OpenRouterEmbedding(BaseEmbedding):
    """
    Custom embedding class for OpenRouter API.

    OpenRouter provides an OpenAI-compatible API, but LlamaIndex's OpenAIEmbedding
    validates against a hardcoded list of OpenAI models. This class bypasses that
    validation to work with any model on OpenRouter.
    """

    def __init__(
        self,
        model: str,
        api_key: str,
        api_base: str = "https://openrouter.ai/api/v1",
        **kwargs: Any,
    ):
        """
        Initialize OpenRouter embedding client.

        Args:
            model: Model name (e.g., "qwen/qwen3-embedding-8b")
            api_key: OpenRouter API key
            api_base: OpenRouter API base URL
            **kwargs: Additional arguments passed to BaseEmbedding
        """
        super().__init__(**kwargs)
        self._model = model
        self._client = OpenAI(
            api_key=api_key,
            base_url=api_base,
        )

    @classmethod
    def class_name(cls) -> str:
        return "OpenRouterEmbedding"

    def _get_query_embedding(self, query: str) -> List[float]:
        """Get embedding for a query string."""
        return self._get_embedding(query)

    def _get_text_embedding(self, text: str) -> List[float]:
        """Get embedding for a text string."""
        return self._get_embedding(text)

    def _get_embedding(self, text: str) -> List[float]:
        """Get embedding from OpenRouter API."""
        response = self._client.embeddings.create(
            input=[text],
            model=self._model,
        )
        return response.data[0].embedding

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Get embeddings for multiple texts (batch processing)."""
        # OpenRouter supports batch embeddings
        response = self._client.embeddings.create(
            input=texts,
            model=self._model,
        )
        return [data.embedding for data in response.data]

    async def _aget_query_embedding(self, query: str) -> List[float]:
        """Async version of _get_query_embedding."""
        # For now, use sync version (can be improved with async OpenAI client)
        return self._get_query_embedding(query)

    async def _aget_text_embedding(self, text: str) -> List[float]:
        """Async version of _get_text_embedding."""
        # For now, use sync version (can be improved with async OpenAI client)
        return self._get_text_embedding(text)

    async def _aget_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        """Async version of _get_text_embeddings."""
        # For now, use sync version (can be improved with async OpenAI client)
        return self._get_text_embeddings(texts)
