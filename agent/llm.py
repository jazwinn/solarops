"""Chat model factory for any OpenAI-compatible endpoint (OpenAI, OpenRouter, Gemini)."""

from __future__ import annotations

from typing import Any

from core.settings import Settings, get_settings
from rag_pipeline.clients import MissingCredentialsError


def build_llm(settings: Settings | None = None) -> Any:
    from langchain_openai import ChatOpenAI

    settings = settings or get_settings()
    if settings.openai_api_key is None:
        raise MissingCredentialsError("OPENAI_API_KEY is not set; required for the triage agent.")
    return ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        openai_api_key=settings.openai_api_key,  # type: ignore[arg-type]
        openai_api_base=settings.openai_base_url,
        request_timeout=settings.llm_timeout_s,
        max_retries=settings.llm_max_retries,
    )
