"""Any OpenAI-compatible chat-completions endpoint (cloud APIs, vLLM, LM Studio, llama.cpp).

The API key is read from an environment variable named in the settings, at call time. It is
never stored on the object, logged or put into an error message.
"""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from triage.llm.base import LLMError, LLMRequest, LLMResponse, ProviderInfo, is_loopback


class OpenAICompatibleClient:
    def __init__(
        self,
        model: str,
        *,
        base_url: str,
        api_key_env: str | None = None,
        timeout: float = 120.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key_env = api_key_env
        self._http = httpx.Client(base_url=self.base_url, timeout=timeout, transport=transport)

    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo(
            provider="openai_compatible",
            model=self.model,
            endpoint=self.base_url,
            local=is_loopback(self.base_url),
        )

    def _headers(self) -> dict[str, str]:
        if not self.api_key_env:
            return {}
        key = os.environ.get(self.api_key_env)
        if not key:
            raise LLMError(f"environment variable {self.api_key_env} is not set")
        return {"Authorization": f"Bearer {key}"}

    def generate(self, request: LLMRequest) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "temperature": request.temperature,
            "seed": request.seed,
            "max_tokens": request.max_tokens,
        }
        if request.json_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": dict(request.json_schema)},
            }
        started = time.perf_counter()
        try:
            response = self._http.post("/chat/completions", json=body, headers=self._headers())
        except httpx.HTTPError as error:
            raise LLMError(f"endpoint unreachable: {type(error).__name__}") from None
        if response.status_code != 200:
            raise LLMError(f"endpoint returned HTTP {response.status_code}")
        data = response.json()
        try:
            text = str(data["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError):
            raise LLMError("response has no message content") from None
        usage = data.get("usage") or {}
        return LLMResponse(
            text=text,
            model=str(data.get("model", self.model)),
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            seconds=time.perf_counter() - started,
        )
