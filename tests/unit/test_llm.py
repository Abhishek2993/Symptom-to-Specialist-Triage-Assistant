"""LLM provider layer: request format, locality, error hygiene and the evaluation cache."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from triage.llm.base import (
    ChatMessage,
    LLMError,
    LLMRequest,
    LLMResponse,
    ProviderInfo,
    is_loopback,
)
from triage.llm.cache import CachedClient, request_key
from triage.llm.factory import LLMSettings, build_client
from triage.llm.ollama import OllamaClient
from triage.llm.openai_compat import OpenAICompatibleClient

SECRET_SYMPTOM = "crushing chest pain radiating to the left arm"
REQUEST = LLMRequest(
    messages=(ChatMessage("system", "sys"), ChatMessage("user", SECRET_SYMPTOM)),
    json_schema={"type": "object"},
    max_tokens=50,
    seed=3,
)


@pytest.mark.parametrize(
    ("url", "local"),
    [
        ("http://127.0.0.1:11434", True),
        ("http://localhost:11434", True),
        ("http://[::1]:8000/v1", True),
        ("http://127.8.9.1", True),
        ("http://192.168.1.20:11434", False),
        ("https://api.example.com/v1", False),
        ("not a url", False),
    ],
)
def test_is_loopback(url: str, local: bool) -> None:
    assert is_loopback(url) is local


def _ollama(handler: httpx.MockTransport, host: str = "http://127.0.0.1:11434") -> OllamaClient:
    return OllamaClient("m", host=host, transport=handler)


def test_ollama_request_and_digest() -> None:
    seen: dict[str, object] = {}

    def handle(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": "m:latest", "digest": "abc"}]})
        seen.update(json.loads(request.content))
        return httpx.Response(
            200,
            json={"message": {"content": "{}"}, "prompt_eval_count": 7, "eval_count": 2},
        )

    client = _ollama(httpx.MockTransport(handle))
    response = client.generate(REQUEST)
    assert response.text == "{}" and response.prompt_tokens == 7
    assert seen["stream"] is False and seen["think"] is False
    assert seen["format"] == {"type": "object"}
    options = seen["options"]
    assert isinstance(options, dict)
    assert options["temperature"] == 0.0 and options["seed"] == 3 and options["num_predict"] == 50
    info = client.info
    assert info.local and info.model_digest == "abc" and info.provider == "ollama"
    assert not _ollama(httpx.MockTransport(handle), "http://10.0.0.5:11434").info.local


def test_ollama_errors_never_contain_request_content() -> None:
    def fail(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=f"server echoed: {request.content.decode()}")

    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    for handler in (fail, unreachable):
        with pytest.raises(LLMError) as error:
            _ollama(httpx.MockTransport(handler)).generate(REQUEST)
        assert SECRET_SYMPTOM not in str(error.value)


def test_openai_compatible(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def handle(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": "x",
                "choices": [{"message": {"content": "{}"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1},
            },
        )

    client = OpenAICompatibleClient(
        "x",
        base_url="https://api.example.com/v1",
        api_key_env="TEST_KEY",
        transport=httpx.MockTransport(handle),
    )
    with pytest.raises(LLMError, match="TEST_KEY"):
        client.generate(REQUEST)
    monkeypatch.setenv("TEST_KEY", "sk-secret")
    assert client.generate(REQUEST).completion_tokens == 1
    assert seen["auth"] == "Bearer sk-secret"
    body = seen["body"]
    assert isinstance(body, dict) and body["response_format"]["type"] == "json_schema"
    assert not client.info.local
    assert "sk-secret" not in repr(client.info)


def test_factory() -> None:
    assert isinstance(build_client(LLMSettings(model="m")), OllamaClient)
    cloud = build_client(
        LLMSettings(provider="openai_compatible", model="m", endpoint="https://x.example/v1")
    )
    assert isinstance(cloud, OpenAICompatibleClient) and not cloud.info.local
    with pytest.raises(ValueError):
        LLMSettings(model="m", provider="other")  # type: ignore[arg-type]


class CountingClient:
    def __init__(self, digest: str = "d1") -> None:
        self.calls = 0
        self.digest = digest

    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo("fake", "m", "http://127.0.0.1", True, self.digest)

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        return LLMResponse(text=f"answer {self.calls}", model="m", seconds=1.5)


def test_cache_returns_stored_answer(tmp_path: Path) -> None:
    inner = CountingClient()
    cached = CachedClient(inner, tmp_path)
    first = cached.generate(REQUEST)
    second = cached.generate(REQUEST)
    assert first.text == second.text == "answer 1" and second.cached and inner.calls == 1
    assert (cached.hits, cached.misses) == (1, 1)
    other = LLMRequest(messages=(ChatMessage("user", "different"),))
    assert cached.generate(other).text == "answer 2"


def test_cache_key_depends_on_model_digest() -> None:
    assert request_key(CountingClient("d1").info, REQUEST) != request_key(
        CountingClient("d2").info, REQUEST
    )
