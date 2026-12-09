"""Okapi BM25, implemented directly (the corpus is a few thousand chunks).

The lexical baseline. Medical text has many exact terms (drug names, "hemoptysis") that
dense models can blur, and BM25 is fully transparent.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    """a about above after again against all am an and any are as at be because been before
    being below between both but by can could did do does doing down during each few for from
    further had has have having he her here hers him his how i if in into is it its itself just
    me more most my no nor not now of off on once only or other our out over own same she should
    so some such than that the their them then there these they this those through to too under
    until up very was we were what when where which while who whom why will with would you your
    yours yourself experiencing feel feeling""".split()  # noqa: SIM905
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


class BM25:
    def __init__(self, documents: Sequence[str], *, k1: float = 1.5, b: float = 0.75) -> None:
        if not documents:
            raise ValueError("BM25 needs at least one document")
        self.k1, self.b = k1, b
        tokens = [tokenize(d) for d in documents]
        self.n_docs = len(tokens)
        self.doc_len = np.array([len(t) for t in tokens], dtype=np.float64)
        self.avg_len = float(self.doc_len.mean()) or 1.0
        self.postings: dict[str, tuple[npt.NDArray[np.int64], npt.NDArray[np.float64]]] = {}
        index: dict[str, tuple[list[int], list[float]]] = {}
        for doc, words in enumerate(tokens):
            for term, count in Counter(words).items():
                docs, counts = index.setdefault(term, ([], []))
                docs.append(doc)
                counts.append(float(count))
        for term, (docs, counts) in index.items():
            self.postings[term] = (np.array(docs, dtype=np.int64), np.array(counts))

    def idf(self, term: str) -> float:
        n = len(self.postings[term][0]) if term in self.postings else 0
        return math.log(1.0 + (self.n_docs - n + 0.5) / (n + 0.5))

    def scores(self, query: str) -> npt.NDArray[np.float64]:
        out = np.zeros(self.n_docs)
        norm = self.k1 * (1.0 - self.b + self.b * self.doc_len / self.avg_len)
        for term in set(tokenize(query)):
            if term not in self.postings:
                continue
            docs, tf = self.postings[term]
            out[docs] += self.idf(term) * tf * (self.k1 + 1.0) / (tf + norm[docs])
        return out
