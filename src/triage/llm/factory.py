"""Build an LLM client from settings (YAML / environment), so providers can be swapped."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from triage.llm.base import LLMClient
from triage.llm.ollama import DEFAULT_HOST, OllamaClient
from triage.llm.openai_compat import OpenAICompatibleClient


class LLMSettings(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: Literal["ollama", "openai_compatible"] = "ollama"
    model: str = Field(min_length=1)
    endpoint: str = DEFAULT_HOST
    api_key_env: str | None = None
    timeout_seconds: float = Field(default=300.0, gt=0)
    num_ctx: int = Field(default=4096, ge=512)
    think: bool | None = False
    seed: int = 0


def build_client(settings: LLMSettings) -> LLMClient:
    if settings.provider == "ollama":
        return OllamaClient(
            settings.model,
            host=settings.endpoint,
            timeout=settings.timeout_seconds,
            num_ctx=settings.num_ctx,
            think=settings.think,
        )
    return OpenAICompatibleClient(
        settings.model,
        base_url=settings.endpoint,
        api_key_env=settings.api_key_env,
        timeout=settings.timeout_seconds,
    )
