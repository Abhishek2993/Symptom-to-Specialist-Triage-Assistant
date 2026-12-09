"""Retrieval and the grounding-support decision.

Two questions are asked of the corpus:

1. **Search:** which passages best match a query (optionally restricted to the passages of
   given conditions)? Three methods: BM25, dense (cosine similarity), hybrid (reciprocal rank
   fusion of the two).
2. **Support:** do the sources for a candidate condition clearly describe the patient's
   symptoms? The condition's *rank* among all conditions (by its best-matching passage) is
   used, not a raw similarity: raw cosine values are not comparable across queries, whereas
   "the passages about this condition match these symptoms better than those of all but R-1
   other conditions" is. Candidates outside the top ``max_rank`` are not explained; the user
   gets "insufficient information - see a general physician" for them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import numpy.typing as npt

from triage.corpus.chunks import Chunk
from triage.retrieval.bm25 import BM25
from triage.retrieval.embedding import Embedder, Matrix

Method = Literal["bm25", "dense", "hybrid"]
METHODS: tuple[Method, ...] = ("bm25", "dense", "hybrid")
RRF_K = 60  # standard reciprocal-rank-fusion constant (Cormack et al. 2009)

FloatMatrix = npt.NDArray[np.float64]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    rank: int


@dataclass(frozen=True)
class Support:
    condition: str
    status: Literal["supported", "weak", "no_source"]
    rank: int | None  # condition rank among all conditions with sources (1 = best)
    hits: tuple[Hit, ...]  # best passages for this condition, for citation


def _ranks(scores: FloatMatrix) -> FloatMatrix:
    """Rank (1 = best) of every column in every row."""
    order = np.argsort(-scores, axis=1, kind="stable")
    ranks = np.empty_like(order)
    rows = np.arange(scores.shape[0])[:, None]
    ranks[rows, order] = np.arange(1, scores.shape[1] + 1)[None, :]
    return ranks.astype(np.float64)


class Retriever:
    def __init__(
        self,
        chunks: Sequence[Chunk],
        embedder: Embedder | None = None,
        passage_embeddings: Matrix | None = None,
    ) -> None:
        if not chunks:
            raise ValueError("empty corpus")
        self.chunks = tuple(chunks)
        self.bm25 = BM25([c.for_retrieval() for c in self.chunks])
        self.embedder = embedder
        if embedder is not None and passage_embeddings is None:
            passage_embeddings = embedder.embed_passages([c.for_retrieval() for c in self.chunks])
        self.embeddings = passage_embeddings
        self.conditions: tuple[str, ...] = tuple(
            sorted({name for c in self.chunks for name in c.conditions})
        )
        self._condition_index = {name: i for i, name in enumerate(self.conditions)}
        # membership[i, j]: chunk i may explain condition j
        self.membership = np.zeros((len(self.chunks), len(self.conditions)), dtype=np.bool_)
        for i, chunk in enumerate(self.chunks):
            for name in chunk.conditions:
                self.membership[i, self._condition_index[name]] = True

    # ------------------------------------------------------------------ scoring

    def score_matrix(self, queries: Sequence[str], method: Method) -> FloatMatrix:
        """(queries x chunks) scores; higher is better. Hybrid scores are RRF values."""
        if method == "bm25":
            return np.vstack([self.bm25.scores(q) for q in queries])
        if self.embedder is None or self.embeddings is None:
            raise RuntimeError(f"method {method!r} needs an embedder")
        query_vectors = self.embedder.embed_queries(queries)
        dense: FloatMatrix = (query_vectors @ self.embeddings.T).astype(np.float64)
        if method == "dense":
            return dense
        lexical = np.vstack([self.bm25.scores(q) for q in queries])
        fused: FloatMatrix = 1.0 / (RRF_K + _ranks(dense)) + 1.0 / (RRF_K + _ranks(lexical))
        return fused

    def condition_scores(self, scores: FloatMatrix) -> FloatMatrix:
        """(queries x conditions): best passage score per condition."""
        out = np.full((scores.shape[0], len(self.conditions)), -np.inf)
        for j in range(len(self.conditions)):
            members = self.membership[:, j]
            out[:, j] = scores[:, members].max(axis=1)
        return out

    def condition_ranks(self, scores: FloatMatrix) -> FloatMatrix:
        return _ranks(self.condition_scores(scores))

    # ------------------------------------------------------------------ single queries

    def search(
        self,
        query: str,
        k: int = 5,
        method: Method = "hybrid",
        conditions: Sequence[str] | None = None,
    ) -> list[Hit]:
        scores = self.score_matrix([query], method)[0]
        allowed = np.ones(len(self.chunks), dtype=np.bool_)
        if conditions is not None:
            cols = [self._condition_index[c] for c in conditions if c in self._condition_index]
            allowed = self.membership[:, cols].any(axis=1) if cols else ~allowed
        candidates = np.flatnonzero(allowed)
        order = candidates[np.argsort(-scores[candidates], kind="stable")][:k]
        return [Hit(self.chunks[i], float(scores[i]), r + 1) for r, i in enumerate(order)]

    def support(
        self,
        query: str,
        condition: str,
        *,
        max_rank: int,
        method: Method = "hybrid",
        k: int = 3,
    ) -> Support:
        if condition not in self._condition_index:
            return Support(condition, "no_source", None, ())
        scores = self.score_matrix([query], method)
        rank = int(self.condition_ranks(scores)[0, self._condition_index[condition]])
        hits = tuple(self.search(query, k=k, method=method, conditions=[condition]))
        return Support(condition, "supported" if rank <= max_rank else "weak", rank, hits)
