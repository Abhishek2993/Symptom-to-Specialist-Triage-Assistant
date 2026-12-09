"""Dense text embeddings behind a small protocol, so models can be swapped.

Default: BAAI/bge-small-en-v1.5 through fastembed (ONNX runtime, CPU, ~130 MB, no PyTorch).
It runs locally, so no text leaves the machine (docs/DATA_FLOW.md). A biomedical encoder
(e.g. MedCPT) can be added by implementing :class:`Embedder`.
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np
import numpy.typing as npt

from triage.paths import CACHE_DIR

Matrix = npt.NDArray[np.float32]
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


class Embedder(Protocol):
    name: str

    def embed_passages(self, texts: Sequence[str]) -> Matrix: ...

    def embed_queries(self, texts: Sequence[str]) -> Matrix: ...


def _normalise(matrix: Matrix) -> Matrix:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    result: Matrix = (matrix / np.maximum(norms, 1e-12)).astype(np.float32)
    return result


class FastEmbedder:
    """fastembed wrapper; ``embed_queries`` adds the model's query instruction (BGE)."""

    def __init__(
        self, name: str = DEFAULT_MODEL, cache_dir: Path = CACHE_DIR / "fastembed"
    ) -> None:
        from fastembed import TextEmbedding  # heavy import, only when used

        self.name = name
        self._model = TextEmbedding(name, cache_dir=str(cache_dir))

    def embed_passages(self, texts: Sequence[str]) -> Matrix:
        return _normalise(np.array(list(self._model.passage_embed(list(texts))), dtype=np.float32))

    def embed_queries(self, texts: Sequence[str]) -> Matrix:
        return _normalise(np.array(list(self._model.query_embed(list(texts))), dtype=np.float32))


def cached_passage_embeddings(embedder: Embedder, texts: Sequence[str], cache_dir: Path) -> Matrix:
    """Embeddings of the corpus, cached on disk keyed by model and exact texts."""
    digest = hashlib.sha256(("\x00".join([embedder.name, *texts])).encode()).hexdigest()[:16]
    path = cache_dir / f"passages_{digest}.npy"
    if path.exists():
        cached: Matrix = np.load(path)
        if cached.shape[0] == len(texts):
            return cached
    matrix = embedder.embed_passages(texts)
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, matrix)
    return matrix
