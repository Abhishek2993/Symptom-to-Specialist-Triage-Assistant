"""Response cache for **evaluation runs only**.

Caching makes evaluation reproducible and resumable: the same request to the same model
(same digest) returns the stored answer. It writes prompts' hashes and responses to disk, so it
must never wrap the client the app uses for real users (ADR 0002: no persistence of answers).
The evaluation only ever sends synthetic DDXPlus patients through it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from triage.llm.base import LLMClient, LLMRequest, LLMResponse, ProviderInfo


def request_key(info: ProviderInfo, request: LLMRequest) -> str:
    payload = {
        "provider": info.provider,
        "model": info.model,
        "digest": info.model_digest,
        "request": asdict(request),
    }
    blob = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class CachedClient:
    def __init__(self, inner: LLMClient, cache_dir: Path) -> None:
        self.inner = inner
        self.cache_dir = cache_dir
        self.hits = 0
        self.misses = 0

    @property
    def info(self) -> ProviderInfo:
        return self.inner.info

    def generate(self, request: LLMRequest) -> LLMResponse:
        key = request_key(self.inner.info, request)
        path = self.cache_dir / key[:2] / f"{key}.json"
        if path.exists():
            self.hits += 1
            stored = json.loads(path.read_text(encoding="utf-8"))
            return LLMResponse(**(stored | {"cached": True}))
        self.misses += 1
        response = self.inner.generate(request)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(response), ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
        return response
