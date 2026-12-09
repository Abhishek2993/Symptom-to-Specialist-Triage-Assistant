from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pytest
import yaml

from triage.corpus.chunks import Chunk
from triage.data.ddxplus import DDXPlusRelease, Evidence, Patient
from triage.evaluation.retrieval import (
    RetrievalConfig,
    _choose_max_rank,
    distractor,
    phrase,
    symptom_query,
)
from triage.paths import REPO_ROOT
from triage.retrieval.bm25 import BM25, tokenize
from triage.retrieval.embedding import Matrix, cached_passage_embeddings
from triage.retrieval.retriever import Retriever, _ranks

VOCAB = ["chest", "pain", "breath", "cough", "fever", "sneez", "nose", "wheez", "leg", "swell"]


class FakeEmbedder:
    """Deterministic bag-of-stems embedder: enough to test the plumbing, no model download."""

    name = "fake"

    def __init__(self) -> None:
        self.calls = 0

    def _embed(self, texts: Sequence[str]) -> Matrix:
        self.calls += 1
        out = np.zeros((len(texts), len(VOCAB)), dtype=np.float32)
        for i, text in enumerate(texts):
            for j, stem in enumerate(VOCAB):
                out[i, j] = text.lower().count(stem)
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        result: Matrix = out / np.maximum(norms, 1e-12)
        return result

    def embed_passages(self, texts: Sequence[str]) -> Matrix:
        return self._embed(texts)

    def embed_queries(self, texts: Sequence[str]) -> Matrix:
        return self._embed(texts)


def chunk(cid: str, conditions: tuple[str, ...], text: str, source: str = "medlineplus") -> Chunk:
    return Chunk(
        id=cid,
        source=source,  # type: ignore[arg-type]
        tier=1 if source == "medlineplus" else 2,
        document_id=cid,
        title=cid,
        section="Overview",
        url="u",
        licence="public-domain",
        attribution="a",
        conditions=conditions,
        text=text,
    )


CHUNKS = [
    chunk("pe1", ("Pulmonary embolism",), "Sudden chest pain and shortness of breath."),
    chunk("pe2", ("Pulmonary embolism",), "A swollen leg can come before it.", "pmc"),
    chunk("cold", ("URTI",), "Sneezing, a runny nose, cough and mild fever."),
    chunk("asthma", ("Asthma",), "Wheezing, cough and shortness of breath."),
    chunk("sinus", ("Acute rhinosinusitis", "Chronic rhinosinusitis"), "Blocked nose."),
]


@pytest.fixture
def retriever() -> Retriever:
    return Retriever(CHUNKS, FakeEmbedder())


def test_bm25_matches_formula() -> None:
    docs = ["chest pain", "chest chest cough", "fever"]
    bm25 = BM25(docs)
    n, k1, b = 3, 1.5, 0.75
    avg = (2 + 3 + 1) / 3
    idf = math.log(1 + (n - 2 + 0.5) / (2 + 0.5))
    expected = idf * 2 * (k1 + 1) / (2 + k1 * (1 - b + b * 3 / avg))
    assert bm25.scores("chest")[1] == pytest.approx(expected)
    assert bm25.scores("the and of").sum() == 0.0  # stopwords only
    assert bm25.scores("unknown")[0] == 0.0
    assert tokenize("Do you have a COUGH?") == ["cough"]
    with pytest.raises(ValueError):
        BM25([])


def test_ranks() -> None:
    np.testing.assert_array_equal(_ranks(np.array([[0.1, 0.9, 0.5]])), [[3, 1, 2]])


@pytest.mark.parametrize("method", ["bm25", "dense", "hybrid"])
def test_search_finds_the_right_condition(retriever: Retriever, method: str) -> None:
    hits = retriever.search("chest pain, short of breath", k=2, method=method)  # type: ignore[arg-type]
    assert hits[0].chunk.id == "pe1" and hits[0].rank == 1
    filtered = retriever.search("cough", k=5, method=method, conditions=["URTI"])  # type: ignore[arg-type]
    assert [h.chunk.id for h in filtered] == ["cold"]
    assert retriever.search("cough", method=method, conditions=["Nope"]) == []  # type: ignore[arg-type]


def test_shared_chunks_count_for_every_condition(retriever: Retriever) -> None:
    assert set(retriever.conditions) >= {"Acute rhinosinusitis", "Chronic rhinosinusitis"}
    scores = retriever.score_matrix(["blocked nose"], "bm25")
    per_condition = dict(
        zip(retriever.conditions, retriever.condition_scores(scores)[0], strict=True)
    )
    assert per_condition["Acute rhinosinusitis"] == per_condition["Chronic rhinosinusitis"] > 0


def test_support(retriever: Retriever) -> None:
    query = "chest pain and shortness of breath, swollen leg"
    good = retriever.support(query, "Pulmonary embolism", max_rank=1, method="hybrid")
    assert good.status == "supported" and good.rank == 1
    assert {h.chunk.id for h in good.hits} == {"pe1", "pe2"}
    weak = retriever.support(query, "URTI", max_rank=1, method="hybrid")
    assert weak.status == "weak" and weak.rank is not None and weak.rank > 1
    none = retriever.support(query, "Myocarditis", max_rank=1)
    assert none.status == "no_source" and none.hits == ()


def test_dense_needs_embedder() -> None:
    lexical_only = Retriever(CHUNKS)
    assert lexical_only.search("fever", method="bm25")[0].chunk.id == "cold"
    with pytest.raises(RuntimeError, match="embedder"):
        lexical_only.search("fever", method="dense")
    with pytest.raises(ValueError):
        Retriever([])


def test_embedding_cache(tmp_path: Path) -> None:
    embedder = FakeEmbedder()
    texts = ["chest pain", "fever"]
    first = cached_passage_embeddings(embedder, texts, tmp_path)
    second = cached_passage_embeddings(embedder, texts, tmp_path)
    np.testing.assert_array_equal(first, second)
    assert embedder.calls == 1
    cached_passage_embeddings(embedder, [*texts, "cough"], tmp_path)
    assert embedder.calls == 2


# ---------------------------------------------------------------------- evaluation helpers


def test_phrase() -> None:
    assert phrase("Do you have a cough?") == "a cough"
    assert phrase("Are you experiencing shortness of breath?") == "experiencing shortness of breath"
    assert phrase("Have you had diarrhea?") == "had diarrhea"
    assert phrase("Pain intensity?") == "pain intensity"


def test_symptom_query(mini_release: DDXPlusRelease) -> None:
    patient = next(iter(mini_release.patients("test")))  # URTI: fever, cough, pain at forehead
    query = symptom_query(patient, mini_release)
    assert "fever" in query and "cough" in query
    assert "forehead" in query and "cheek (R)" in query
    assert "travel" not in query.lower()  # antecedents are left out


def test_distractor_prefers_differential() -> None:
    rng = np.random.default_rng(0)
    patient = Patient(
        30, "F", "URTI", (Evidence("E_91"),), "E_91", (("URTI", 0.6), ("Pneumonia", 0.3))
    )
    assert distractor(patient, rng, ["URTI", "Pneumonia", "Asthma"]) == "Pneumonia"
    alone = Patient(30, "F", "URTI", (), "E_91", (("URTI", 1.0),))
    assert distractor(alone, rng, ["URTI", "Asthma"]) == "Asthma"


def test_choose_max_rank() -> None:
    true_rank = np.array([1, 1, 2, 3, 9], dtype=np.float64)
    wrong_rank = np.array([1, 5, 6, 7, np.inf])
    best, rows = _choose_max_rank(true_rank, wrong_rank, [1, 3, 10])
    assert best == 3  # 0.8 - 0.2 beats 0.4 - 0.2 and 1.0 - 0.8
    assert rows[1]["true_support"] == pytest.approx(0.8)
    assert rows[1]["wrong_support"] == pytest.approx(0.2)


def test_shipped_retrieval_config() -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "phase4.yaml").read_text())
    config = RetrievalConfig.model_validate(raw)
    assert config.n_test > config.n_validation
    with pytest.raises(ValueError):
        RetrievalConfig.model_validate(raw | {"max_rank_grid": [0]})
