"""LLM client abstraction with Ollama and OpenAI-compatible implementations."""
from __future__ import annotations

import json
import time
from typing import AsyncIterator, Optional, Protocol, runtime_checkable

import httpx
from ollama import AsyncClient as OllamaAsyncClient

from src.config import settings
from src.logging_config import get_logger

logger = get_logger(__name__)


@runtime_checkable
class LLMClient(Protocol):
    """Abstract interface for LLM backends."""

    @property
    def provider_name(self) -> str:
        """Human-readable provider identifier."""
        ...

    async def generate_stream(
        self, messages: list[dict], **kwargs
    ) -> AsyncIterator[str]:
        """Stream generated tokens."""
        ...

    async def generate(
        self, messages: list[dict], **kwargs
    ) -> str:
        """Generate a complete response."""
        ...

    async def health_check(self) -> bool:
        """Check if the LLM backend is reachable."""
        ...


class OllamaClient:
    """Ollama LLM client using the official ollama Python package."""

    provider_name = "ollama"

    def __init__(self) -> None:
        self._client = OllamaAsyncClient(host=settings.ollama_base_url)
        self._model = settings.ollama_model
        logger.info("ollama_client_initialized", base_url=settings.ollama_base_url, model=self._model)

    async def generate_stream(
        self, messages: list[dict], **kwargs
    ) -> AsyncIterator[str]:
        """Stream tokens from Ollama."""
        t_start = time.perf_counter()
        first_token = True
        token_count = 0

        try:
            stream = await self._client.chat(
                model=self._model,
                messages=messages,
                stream=True,
                options={
                    "temperature": kwargs.get("temperature", 0.2),
                    "num_predict": kwargs.get("max_tokens", 2048),
                },
            )

            async for chunk in stream:
                content = chunk.message.content or ""
                if content:
                    if first_token:
                        t_first = time.perf_counter()
                        logger.info(
                            "llm_first_token",
                            provider=self.provider_name,
                            ttft_ms=round((t_first - t_start) * 1000, 1),
                        )
                        first_token = False

                    token_count += 1
                    yield content

                if chunk.done:
                    t_end = time.perf_counter()
                    logger.info(
                        "llm_generation_complete",
                        provider=self.provider_name,
                        tokens=token_count,
                        total_ms=round((t_end - t_start) * 1000, 1),
                        eval_count=getattr(chunk, "eval_count", None),
                    )
        except Exception as e:
            logger.error("llm_stream_error", provider=self.provider_name, error=str(e), error_type=type(e).__name__)
            raise

    async def generate(
        self, messages: list[dict], **kwargs
    ) -> str:
        """Generate a complete (non-streaming) response."""
        t_start = time.perf_counter()

        try:
            response = await self._client.chat(
                model=self._model,
                messages=messages,
                stream=False,
                options={
                    "temperature": kwargs.get("temperature", 0.2),
                    "num_predict": kwargs.get("max_tokens", 2048),
                },
            )

            t_end = time.perf_counter()
            content = response.message.content or ""

            logger.info(
                "llm_generation_complete",
                provider=self.provider_name,
                tokens=len(content.split()),
                total_ms=round((t_end - t_start) * 1000, 1),
            )
            return content

        except Exception as e:
            logger.error("llm_generate_error", provider=self.provider_name, error=str(e), error_type=type(e).__name__)
            raise

    async def health_check(self) -> bool:
        """Check if Ollama is reachable and inspect configured model."""
        try:
            models = await self._client.list()
            model_names = [m.model for m in models.models] if models.models else []
            model_base = self._model.split(":")[0]
            available = any(model_base in name for name in model_names)

            if not available:
                logger.warning(
                    "ollama_model_not_found",
                    configured=self._model,
                    available=model_names[:5],
                )
            return True
        except Exception as e:
            logger.error("ollama_health_check_failed", error=str(e))
            return False


class OpenAICompatibleClient:
    """OpenAI-compatible REST/SSE LLM client (supports OpenAI, vLLM, LM Studio, Groq, etc.)."""

    provider_name = "openai-compatible"

    def __init__(
        self,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        http_client: Optional[httpx.AsyncClient] = None,
    ) -> None:
        self._base_url = (base_url or settings.openai_base_url).rstrip("/")
        self._api_key = api_key if api_key is not None else settings.openai_api_key
        self._model = model or settings.openai_model
        headers = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        self._owns_client = http_client is None
        self._client = http_client or httpx.AsyncClient(
            base_url=self._base_url,
            headers=headers,
            timeout=httpx.Timeout(60.0, connect=10.0),
        )
        logger.info("openai_client_initialized", base_url=self._base_url, model=self._model)

    async def generate_stream(
        self, messages: list[dict], **kwargs
    ) -> AsyncIterator[str]:
        """Stream tokens using OpenAI SSE chat completions format."""
        t_start = time.perf_counter()
        first_token = True
        token_count = 0

        payload = {
            "model": self._model,
            "messages": messages,
            "stream": True,
            "temperature": kwargs.get("temperature", 0.2),
            "max_tokens": kwargs.get("max_tokens", 2048),
        }

        try:
            async with self._client.stream("POST", "/chat/completions", json=payload) as resp:
                resp.raise_for_status()
                async for raw_line in resp.aiter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content") or ""
                    if content:
                        if first_token:
                            logger.info(
                                "llm_first_token",
                                provider=self.provider_name,
                                ttft_ms=round((time.perf_counter() - t_start) * 1000, 1),
                            )
                            first_token = False
                        token_count += 1
                        yield content

            logger.info(
                "llm_generation_complete",
                provider=self.provider_name,
                tokens=token_count,
                total_ms=round((time.perf_counter() - t_start) * 1000, 1),
            )
        except Exception as e:
            logger.error("llm_stream_error", provider=self.provider_name, error=str(e), error_type=type(e).__name__)
            raise

    async def generate(
        self, messages: list[dict], **kwargs
    ) -> str:
        """Generate a complete non-streaming chat completion."""
        t_start = time.perf_counter()
        payload = {
            "model": self._model,
            "messages": messages,
            "stream": False,
            "temperature": kwargs.get("temperature", 0.2),
            "max_tokens": kwargs.get("max_tokens", 2048),
        }
        try:
            resp = await self._client.post("/chat/completions", json=payload)
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            content = ""
            if choices:
                content = (choices[0].get("message") or {}).get("content") or ""

            logger.info(
                "llm_generation_complete",
                provider=self.provider_name,
                tokens=len(content.split()),
                total_ms=round((time.perf_counter() - t_start) * 1000, 1),
            )
            return content
        except Exception as e:
            logger.error("llm_generate_error", provider=self.provider_name, error=str(e), error_type=type(e).__name__)
            raise

    async def health_check(self) -> bool:
        """Check if the OpenAI-compatible endpoint responds to /models."""
        try:
            resp = await self._client.get("/models", timeout=5.0)
            return resp.status_code == 200
        except Exception as e:
            logger.error("openai_health_check_failed", error=str(e))
            return False


def create_llm_client(provider: Optional[str] = None) -> LLMClient:
    """Factory returning the configured LLM client backend."""
    selected = (provider or settings.llm_provider).strip().lower()
    if selected in ("openai", "openai-compatible", "openai_compatible", "vllm"):
        return OpenAICompatibleClient()
    if selected != "ollama":
        logger.warning("unknown_llm_provider_fallback_to_ollama", configured=selected)
    return OllamaClient()
