"""Chat model factory. Two providers make the "model change" story real."""

from __future__ import annotations

from typing import Literal

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter

from common.settings import env

ModelName = Literal["ollama", "gemini"]
MODEL_NAMES: tuple[ModelName, ...] = ("ollama", "gemini")


def model_id(name: str) -> str:
    """The concrete model behind a provider name, e.g. 'ollama' -> 'qwen2.5:3b'."""
    if name == "ollama":
        return env("OLLAMA_MODEL", "qwen2.5:3b")
    if name == "gemini":
        return env("GEMINI_MODEL", "gemini-3.5-flash-lite")
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")


def _rate_limiter() -> InMemoryRateLimiter | None:
    """Optional client-side limit (``LLM_RPM`` requests per minute) for free-tier quotas."""
    rpm = float(env("LLM_RPM", "0"))
    if rpm <= 0:
        return None
    return InMemoryRateLimiter(requests_per_second=rpm / 60, check_every_n_seconds=0.1)


def get_llm(name: str) -> BaseChatModel:
    """Return a deterministic (temperature 0) chat model for ``name``."""
    if name == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=model_id(name),
            base_url=env("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
            temperature=0,
            num_ctx=8192,
            rate_limiter=_rate_limiter(),
        )
    if name == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        api_key = env("GEMINI_API_KEY", env("GOOGLE_API_KEY", ""))
        if not api_key:
            raise RuntimeError("Set GEMINI_API_KEY to use the Gemini model")
        return ChatGoogleGenerativeAI(
            model=model_id(name),
            api_key=api_key,
            temperature=0,
            max_retries=3,
            rate_limiter=_rate_limiter(),
        )
    raise ValueError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
