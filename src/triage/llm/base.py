"""Provider-neutral LLM interface.

Privacy rules every provider follows (docs/DATA_FLOW.md):

* Nothing here logs prompts or responses, and error messages never include request content.
* ``ProviderInfo.local`` is ``True`` only when the endpoint is a loopback address. Anything
  else, including an Ollama server on another machine, counts as "leaves this machine" and
  must be disclosed in the UI.
"""

from __future__ import annotations

import ipaddress
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol
from urllib.parse import urlparse

Role = Literal["system", "user", "assistant"]


class LLMError(RuntimeError):
    """The provider failed. Messages carry status information only, never request content."""


@dataclass(frozen=True)
class ChatMessage:
    role: Role
    content: str


@dataclass(frozen=True)
class LLMRequest:
    messages: tuple[ChatMessage, ...]
    json_schema: Mapping[str, Any] | None = None
    max_tokens: int = 400
    temperature: float = 0.0
    seed: int = 0


@dataclass(frozen=True)
class LLMResponse:
    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    seconds: float = 0.0
    cached: bool = False


@dataclass(frozen=True)
class ProviderInfo:
    provider: str
    model: str
    endpoint: str
    local: bool
    model_digest: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)


class LLMClient(Protocol):
    @property
    def info(self) -> ProviderInfo: ...

    def generate(self, request: LLMRequest) -> LLMResponse: ...


def is_loopback(url: str) -> bool:
    """True if ``url`` points at this machine (localhost, 127.0.0.0/8 or ::1)."""
    host = urlparse(url).hostname
    if host is None:
        return False
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False
