"""Custom LLM class for DeepSeek API (OpenAI-compatible)."""
from typing import Any, Callable, Optional, Sequence
from llama_index.core.llms import (
    ChatMessage,
    ChatResponse,
    ChatResponseGen,
    CompletionResponse,
    CompletionResponseGen,
    LLMMetadata,
)
from llama_index.core.llms.callbacks import llm_chat_callback, llm_completion_callback
from llama_index.core.base.llms.types import ChatResponseAsyncGen, CompletionResponseAsyncGen
from llama_index.llms.openai import OpenAI
from openai import OpenAI as OpenAIClient


class DeepSeekLLM(OpenAI):
    """
    Custom LLM class for DeepSeek API.

    DeepSeek provides an OpenAI-compatible API, but LlamaIndex's OpenAI class
    validates against a hardcoded list of OpenAI models. This class bypasses that
    validation to work with DeepSeek models.
    """

    def __init__(
        self,
        model: str = "deepseek-chat",
        api_key: str = None,
        api_base: str = "https://api.deepseek.com",
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        additional_kwargs: Optional[dict] = None,
        **kwargs: Any,
    ):
        """
        Initialize DeepSeek LLM client.

        Args:
            model: Model name (e.g., "deepseek-chat", "deepseek-reasoner")
            api_key: DeepSeek API key
            api_base: DeepSeek API base URL
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            additional_kwargs: Additional arguments for API calls
            **kwargs: Additional arguments passed to parent
        """
        # Initialize parent class with a dummy OpenAI model to pass validation
        # We'll override the actual API calls to use DeepSeek
        super().__init__(
            model="gpt-3.5-turbo",  # Dummy model for validation
            api_key=api_key,
            api_base=api_base,
            temperature=temperature,
            max_tokens=max_tokens,
            additional_kwargs=additional_kwargs,
            **kwargs,
        )

        # Store DeepSeek-specific settings after parent init
        self._deepseek_model = model
        self._deepseek_api_key = api_key
        self._deepseek_api_base = api_base
        self._deepseek_temperature = temperature
        self._deepseek_max_tokens = max_tokens
        self._deepseek_additional_kwargs = additional_kwargs or {}

        # Override the model after initialization
        self.model = model

        # Create DeepSeek client
        self._client = OpenAIClient(
            api_key=api_key,
            base_url=api_base,
        )

    @classmethod
    def class_name(cls) -> str:
        return "DeepSeekLLM"

    @property
    def metadata(self) -> LLMMetadata:
        """Get LLM metadata."""
        return LLMMetadata(
            context_window=128000,  # DeepSeek V3.2 supports 128K tokens
            num_output=8192,  # Default max output for deepseek-chat
            is_chat_model=True,
            is_function_calling_model=True,
            model_name=self._deepseek_model,
        )

    @llm_chat_callback()
    def chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        """Chat with DeepSeek."""
        # Convert ChatMessage to OpenAI format
        openai_messages = [
            {"role": msg.role.value, "content": msg.content} for msg in messages
        ]

        # Merge kwargs with stored settings
        call_kwargs = {
            "model": self._deepseek_model,
            "messages": openai_messages,
            "temperature": kwargs.get("temperature", self._deepseek_temperature),
            "max_tokens": kwargs.get("max_tokens", self._deepseek_max_tokens),
            **self._deepseek_additional_kwargs,
            **kwargs,
        }

        # Remove None values
        call_kwargs = {k: v for k, v in call_kwargs.items() if v is not None}

        # Call DeepSeek API
        response = self._client.chat.completions.create(**call_kwargs)

        # Convert to LlamaIndex format
        message = ChatMessage(
            role=response.choices[0].message.role,
            content=response.choices[0].message.content,
        )

        return ChatResponse(
            message=message,
            raw=response.model_dump(),
        )

    @llm_completion_callback()
    def complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        """Complete with DeepSeek."""
        # Convert to chat format (DeepSeek uses chat completions)
        messages = [ChatMessage(role="user", content=prompt)]
        chat_response = self.chat(messages, **kwargs)

        return CompletionResponse(
            text=chat_response.message.content,
            raw=chat_response.raw,
        )

    @llm_chat_callback()
    def stream_chat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponseGen:
        """Stream chat with DeepSeek."""
        # Convert ChatMessage to OpenAI format
        openai_messages = [
            {"role": msg.role.value, "content": msg.content} for msg in messages
        ]

        # Merge kwargs with stored settings
        call_kwargs = {
            "model": self._deepseek_model,
            "messages": openai_messages,
            "temperature": kwargs.get("temperature", self._deepseek_temperature),
            "max_tokens": kwargs.get("max_tokens", self._deepseek_max_tokens),
            "stream": True,
            **self._deepseek_additional_kwargs,
            **kwargs,
        }

        # Remove None values
        call_kwargs = {k: v for k, v in call_kwargs.items() if v is not None}

        # Call DeepSeek API with streaming
        response_gen = self._client.chat.completions.create(**call_kwargs)

        def gen() -> ChatResponseGen:
            content = ""
            role = "assistant"
            for chunk in response_gen:
                if chunk.choices[0].delta.content:
                    content_delta = chunk.choices[0].delta.content
                    content += content_delta
                    yield ChatResponse(
                        message=ChatMessage(role=role, content=content),
                        delta=content_delta,
                        raw=chunk.model_dump(),
                    )

        return gen()

    @llm_completion_callback()
    def stream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseGen:
        """Stream complete with DeepSeek."""
        # Convert to chat format
        messages = [ChatMessage(role="user", content=prompt)]
        chat_gen = self.stream_chat(messages, **kwargs)

        def gen() -> CompletionResponseGen:
            content = ""
            for chat_response in chat_gen:
                content = chat_response.message.content
                yield CompletionResponse(
                    text=content,
                    delta=chat_response.delta,
                    raw=chat_response.raw,
                )

        return gen()

    async def achat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponse:
        """Async chat (for now, use sync version)."""
        return self.chat(messages, **kwargs)

    async def acomplete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponse:
        """Async complete (for now, use sync version)."""
        return self.complete(prompt, formatted=formatted, **kwargs)

    async def astream_chat(
        self, messages: Sequence[ChatMessage], **kwargs: Any
    ) -> ChatResponseAsyncGen:
        """Async stream chat (for now, use sync version)."""
        for response in self.stream_chat(messages, **kwargs):
            yield response

    async def astream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseAsyncGen:
        """Async stream complete (for now, use sync version)."""
        for response in self.stream_complete(prompt, formatted=formatted, **kwargs):
            yield response
