"""Ollama provider (the default, local mode). Uses ``/api/chat`` with JSON-schema output."""

from __future__ import annotations

import time
from typing import Any

import httpx

from triage.llm.base import LLMError, LLMRequest, LLMResponse, ProviderInfo, is_loopback

DEFAULT_HOST = "http://127.0.0.1:11434"


class OllamaClient:
    def __init__(
        self,
        model: str,
        *,
        host: str = DEFAULT_HOST,
        timeout: float = 300.0,
        num_ctx: int = 4096,
        think: bool | None = False,
        keep_alive: str = "30m",
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self.host = host.rstrip("/")
        self.num_ctx = num_ctx
        self.think = think
        self.keep_alive = keep_alive
        self._http = httpx.Client(base_url=self.host, timeout=timeout, transport=transport)
        self._digest: str | None = None

    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo(
            provider="ollama",
            model=self.model,
            endpoint=self.host,
            local=is_loopback(self.host),
            model_digest=self.digest(),
            extra={"num_ctx": self.num_ctx, "think": self.think},
        )

    def digest(self) -> str | None:
        """Content digest of the model as installed (pins the exact weights in reports)."""
        if self._digest is None:
            try:
                response = self._http.get("/api/tags")
                response.raise_for_status()
            except httpx.HTTPError:
                return None
            wanted = {self.model, f"{self.model}:latest"}
            for entry in response.json().get("models", []):
                if entry.get("name") in wanted or entry.get("model") in wanted:
                    self._digest = str(entry.get("digest"))
                    break
        return self._digest

    def generate(self, request: LLMRequest) -> LLMResponse:
        body: dict[str, Any] = {
            "model": self.model,
            "stream": False,
            "keep_alive": self.keep_alive,
            "messages": [{"role": m.role, "content": m.content} for m in request.messages],
            "options": {
                "temperature": request.temperature,
                "seed": request.seed,
                "num_predict": request.max_tokens,
                "num_ctx": self.num_ctx,
            },
        }
        if self.think is not None:
            body["think"] = self.think
        if request.json_schema is not None:
            body["format"] = dict(request.json_schema)
        started = time.perf_counter()
        try:
            response = self._http.post("/api/chat", json=body)
        except httpx.HTTPError as error:
            raise LLMError(f"Ollama unreachable at {self.host}: {type(error).__name__}") from None
        if response.status_code != 200:
            raise LLMError(f"Ollama returned HTTP {response.status_code}")
        data = response.json()
        try:
            text = str(data["message"]["content"])
        except (KeyError, TypeError):
            raise LLMError("Ollama response has no message content") from None
        return LLMResponse(
            text=text,
            model=self.model,
            prompt_tokens=data.get("prompt_eval_count"),
            completion_tokens=data.get("eval_count"),
            seconds=time.perf_counter() - started,
        )
