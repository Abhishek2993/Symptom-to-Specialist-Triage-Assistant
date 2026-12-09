"""Phase 4 retrieval evaluation (protocol: docs/EVALUATION.md §3b).

Queries are DDXPlus patients' own symptoms in words. For each patient we ask:

* **Search:** without being told the condition, does retrieval put a passage about the true
  condition near the top? (hit@k, MRR, condition rank.) This tests whether the corpus and the
  retriever connect symptoms to conditions at all.
* **Support:** the system only explains a candidate condition if its sources rank among the
  top ``max_rank`` conditions for the patient's symptoms. We measure how often the *true*
  condition is supported, and how often a *plausible wrong* condition (the next most likely in
  the patient's DDXPlus differential) is supported. Support for wrong candidates is not an
  error in itself (the explanation says "possible"), but a support rule that supports
  everything is not evidence of anything.

``max_rank`` and the method are chosen on the validation split, then applied unchanged to the
test split.

Usage::

    python -m triage.evaluation.retrieval --config configs/phase4.yaml
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Self

import numpy as np
import numpy.typing as npt
import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from triage.corpus.build import CHUNKS_FILE, LOCK_PATH, REPORT_FILE
from triage.corpus.chunks import read_chunks
from triage.corpus.manifest import load_manifest
from triage.data.ddxplus import DDXPlusRelease, Patient
from triage.data.synthetic import is_synthetic
from triage.evaluation import metrics as m
from triage.evaluation.retrieval_report import write_retrieval_report
from triage.paths import REPO_ROOT
from triage.pipeline import provenance
from triage.pipeline.train import load_patients
from triage.retrieval.embedding import DEFAULT_MODEL, FastEmbedder, cached_passage_embeddings
from triage.retrieval.retriever import METHODS, Method, Retriever

BoolArray = npt.NDArray[np.bool_]


class RetrievalConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z0-9_-]+$")
    seed: int
    data_dir: Path
    corpus_dir: Path
    report_dir: Path
    embedding_model: str = DEFAULT_MODEL
    n_validation: int = Field(default=1500, ge=10)
    n_test: int = Field(default=3000, ge=10)
    k_values: tuple[int, ...] = (1, 3, 5, 10)
    max_rank_grid: tuple[int, ...] = (1, 2, 3, 5, 8, 10)
    bootstrap_resamples: int = Field(default=1000, ge=10)

    @model_validator(mode="after")
    def _grids(self) -> Self:
        if not self.k_values or min(self.k_values) < 1:
            raise ValueError("k_values must be positive")
        if not self.max_rank_grid or min(self.max_rank_grid) < 1:
            raise ValueError("max_rank_grid must be positive")
        return self

    def resolve(self, path: Path) -> Path:
        return path if path.is_absolute() else REPO_ROOT / path


def load_retrieval_config(path: Path) -> RetrievalConfig:
    with path.open(encoding="utf-8") as handle:
        return RetrievalConfig.model_validate(yaml.safe_load(handle))


# ---------------------------------------------------------------------- queries

_LEAD = re.compile(
    r"^(do|does|did|are|is|have|has|were|was|can|could)\s+(you|your)\s+(have\s+)?",
    re.IGNORECASE,
)


def phrase(question: str) -> str:
    """'Do you have a cough?' -> 'a cough' (keeps the content words for retrieval)."""
    text = _LEAD.sub("", question.strip()).rstrip("?").strip()
    return text[:1].lower() + text[1:] if text else question


def symptom_query(patient: Patient, release: DDXPlusRelease) -> str:
    """The patient's symptoms (not antecedents) in words; scales are left out."""
    binary: list[str] = []
    valued: dict[str, list[str]] = {}
    for evidence in patient.evidences:
        definition = release.evidences[evidence.name]
        if definition.is_antecedent:
            continue
        if evidence.value is None:
            binary.append(phrase(definition.question_en))
        elif isinstance(evidence.value, str) and evidence.value != definition.default_value:
            valued.setdefault(definition.question_en, []).append(
                definition.meaning_en(evidence.value)
            )
    parts = binary + [f"{phrase(q)}: {', '.join(v)}" for q, v in valued.items()]
    return "; ".join(parts)


def distractor(patient: Patient, rng: np.random.Generator, conditions: Sequence[str]) -> str:
    """Most likely other condition in the patient's DDXPlus differential (else random)."""
    for name, _ in sorted(patient.differential, key=lambda x: -x[1]):
        if name != patient.pathology:
            return name
    others = [c for c in conditions if c != patient.pathology]
    return str(rng.choice(others))


# ---------------------------------------------------------------------- metrics


def _search_metrics(
    retriever: Retriever,
    scores: npt.NDArray[np.float64],
    truth: Sequence[str],
    k_values: Sequence[int],
) -> dict[str, npt.NDArray[np.float64]]:
    """Per-query indicators for queries whose true condition has passages."""
    index = {c: j for j, c in enumerate(retriever.conditions)}
    rows = [i for i, t in enumerate(truth) if t in index]
    cols = [index[truth[i]] for i in rows]
    relevant = retriever.membership[:, cols].T  # (queries, chunks)
    order = np.argsort(-scores[rows], axis=1, kind="stable")
    hit_matrix = np.take_along_axis(relevant, order, axis=1)
    first = np.where(hit_matrix.any(axis=1), hit_matrix.argmax(axis=1) + 1, np.inf)
    condition_rank = retriever.condition_ranks(scores[rows])[np.arange(len(rows)), cols]
    out: dict[str, npt.NDArray[np.float64]] = {
        f"hit@{k}": (first <= k).astype(np.float64) for k in k_values
    }
    out["mrr"] = 1.0 / first
    out["condition_rank"] = condition_rank
    return out


def _support(
    retriever: Retriever, scores: npt.NDArray[np.float64], names: Sequence[str]
) -> npt.NDArray[np.float64]:
    """Condition rank of each named condition (inf if it has no passages)."""
    index = {c: j for j, c in enumerate(retriever.conditions)}
    ranks = retriever.condition_ranks(scores)
    return np.array(
        [ranks[i, index[n]] if n in index else np.inf for i, n in enumerate(names)],
        dtype=np.float64,
    )


def _choose_max_rank(
    true_rank: npt.NDArray[np.float64], wrong_rank: npt.NDArray[np.float64], grid: Sequence[int]
) -> tuple[int, list[dict[str, float]]]:
    """Maximise (true support - wrong support); ties go to the smaller (stricter) rank."""
    rows = []
    for r in sorted(grid):
        t, w = float((true_rank <= r).mean()), float((wrong_rank <= r).mean())
        rows.append({"max_rank": r, "true_support": t, "wrong_support": w, "youden": t - w})
    best = max(rows, key=lambda x: (round(x["youden"], 9), -x["max_rank"]))
    return int(best["max_rank"]), rows


def _sample(release: DDXPlusRelease, split: str, n: int, rng: np.random.Generator) -> list[Patient]:
    patients = load_patients(release, split, None, adults_only=True)  # type: ignore[arg-type]
    chosen = np.sort(rng.choice(len(patients), size=min(n, len(patients)), replace=False))
    return [patients[i] for i in chosen]


def evaluate_retrieval(config: RetrievalConfig, *, log: bool = True) -> Path:
    started = time.perf_counter()

    def say(message: str) -> None:
        if log:
            print(f"[{time.perf_counter() - started:7.1f}s] {message}", flush=True)

    corpus_dir = config.resolve(config.corpus_dir)
    chunks = read_chunks(corpus_dir / CHUNKS_FILE)
    build_report = json.loads((corpus_dir / REPORT_FILE).read_text())
    manifest = load_manifest()
    embedder = FastEmbedder(config.embedding_model)
    texts = [c.for_retrieval() for c in chunks]
    embeddings = cached_passage_embeddings(embedder, texts, corpus_dir / "embeddings")
    retriever = Retriever(chunks, embedder, embeddings)
    say(f"{len(chunks):,} chunks for {len(retriever.conditions)} conditions; index ready")

    data_dir = config.resolve(config.data_dir)
    release = DDXPlusRelease.from_dir(data_dir)
    all_conditions = sorted(release.conditions)
    splits: dict[str, dict[str, Any]] = {}
    for split, n, salt in (("validate", config.n_validation, 1), ("test", config.n_test, 2)):
        rng = np.random.default_rng([config.seed, salt])
        patients = _sample(release, split, n, rng)
        queries = [symptom_query(p, release) for p in patients]
        truth = [p.pathology for p in patients]
        wrong = [distractor(p, rng, all_conditions) for p in patients]
        per_method: dict[str, Any] = {}
        for each in METHODS:
            scores = retriever.score_matrix(queries, each)
            per_method[each] = {
                "search": _search_metrics(retriever, scores, truth, config.k_values),
                "true_rank": _support(retriever, scores, truth),
                "wrong_rank": _support(retriever, scores, wrong),
            }
        splits[split] = {
            "patients": patients,
            "queries": queries,
            "truth": truth,
            "wrong": wrong,
            "methods": per_method,
        }
        say(f"{split}: {len(patients):,} queries scored with {len(METHODS)} methods")

    # ---- choices on validation only
    val = splits["validate"]["methods"]
    method: Method = max(METHODS, key=lambda mth: float(np.mean(val[mth]["search"]["mrr"])))
    max_rank, val_grid = _choose_max_rank(
        val[method]["true_rank"], val[method]["wrong_rank"], config.max_rank_grid
    )
    say(f"chosen on validation: method={method}, max_rank={max_rank}")

    # ---- test results
    test = splits["test"]
    resamples, seed = config.bootstrap_resamples, config.seed

    def ci(values: npt.NDArray[np.float64] | BoolArray) -> dict[str, float | int]:
        return asdict(m.bootstrap_mean(values, n_resamples=resamples, seed=seed))

    search_table = {
        mth: {
            key: ci(vals)
            for key, vals in test["methods"][mth]["search"].items()
            if key != "condition_rank"
        }
        | {
            f"condition@{k}": ci(test["methods"][mth]["search"]["condition_rank"] <= k)
            for k in (1, 3, 5)
        }
        for mth in METHODS
    }
    support_table = {
        mth: {
            "true_support": ci(test["methods"][mth]["true_rank"] <= max_rank),
            "wrong_support": ci(test["methods"][mth]["wrong_rank"] <= max_rank),
        }
        for mth in METHODS
    }
    _, test_grid = _choose_max_rank(
        test["methods"][method]["true_rank"],
        test["methods"][method]["wrong_rank"],
        config.max_rank_grid,
    )

    covered = set(retriever.conditions)
    truth_arr = np.array(test["truth"])
    true_rank = test["methods"][method]["true_rank"]
    wrong_rank = test["methods"][method]["wrong_rank"]
    wrong_arr = np.array(test["wrong"])
    by_source = build_report["chunks_per_condition"]
    sources = manifest.by_name()
    per_condition = {}
    for name in all_conditions:
        rows = truth_arr == name
        wrong_rows = wrong_arr == name
        per_condition[name] = {
            "medlineplus_topics": [f"{t.title} ({t.fit})" for t in sources[name].medlineplus],
            "pmc_articles": len(sources[name].pmc),
            "chunks": by_source.get(name, {}),
            "n_test": int(rows.sum()),
            "true_support": float((true_rank[rows] <= max_rank).mean()) if rows.any() else None,
            "median_rank": float(np.median(true_rank[rows])) if rows.any() else None,
            "n_as_wrong": int(wrong_rows.sum()),
            "wrong_support": float((wrong_rank[wrong_rows] <= max_rank).mean())
            if wrong_rows.any()
            else None,
        }

    outcome = {
        "supported": float((true_rank <= max_rank).mean()),
        "weak": float(((true_rank > max_rank) & np.isfinite(true_rank)).mean()),
        "no_source": float((~np.isfinite(true_rank)).mean()),
    }
    tier_share = _tier_share(retriever, test, method)
    examples = _examples(retriever, test, method, max_rank)

    payload: dict[str, Any] = {
        "name": config.name,
        "embedding_model": config.embedding_model,
        "corpus": {
            "n_chunks": len(chunks),
            "chunks_by_source": build_report["chunks_by_source"],
            "conditions_with_chunks": len(covered),
            "conditions_without_chunks": build_report["conditions_without_chunks"],
            "dropped_articles": {
                k: v for k, v in build_report["pmc"].items() if v.startswith("dropped")
            },
            "medlineplus_snapshot": build_report["medlineplus_snapshot"],
        },
        "n_validation": len(splits["validate"]["patients"]),
        "n_test": len(test["patients"]),
        "n_test_covered": int(np.isin(truth_arr, list(covered)).sum()),
        "chosen": {"method": method, "max_rank": max_rank},
        "validation": {
            "mrr": {mth: float(np.mean(val[mth]["search"]["mrr"])) for mth in METHODS},
            "max_rank_grid": val_grid,
        },
        "test": {
            "search": search_table,
            "support": support_table,
            "max_rank_grid": test_grid,
            "true_condition_outcome": outcome,
            "tier_share_top3": tier_share,
        },
        "per_condition": per_condition,
        "examples": examples,
        "evaluation_provenance": provenance.collect(
            config_sha256=_sha(config),
            data_lock=LOCK_PATH,
            synthetic=is_synthetic(data_dir),
        ),
    }
    out = config.resolve(config.report_dir)
    write_retrieval_report(payload, out)
    say(f"report written to {out}")
    return out


def _sha(config: RetrievalConfig) -> str:
    import hashlib

    return hashlib.sha256(config.model_dump_json().encode()).hexdigest()


def _tier_share(retriever: Retriever, split: dict[str, Any], method: Method) -> dict[str, float]:
    """Source of the top-3 passages retrieved *within* the true condition (first 300 queries)."""
    counts = {"medlineplus": 0, "pmc": 0}
    covered = set(retriever.conditions)
    for query, truth in list(zip(split["queries"], split["truth"], strict=True))[:300]:
        if truth not in covered:
            continue
        for hit in retriever.search(query, k=3, method=method, conditions=[truth]):
            counts[hit.chunk.source] += 1
    total = sum(counts.values()) or 1
    return {k: v / total for k, v in counts.items()}


def _examples(
    retriever: Retriever, split: dict[str, Any], method: Method, max_rank: int
) -> list[dict[str, Any]]:
    out = []
    for query, truth in list(zip(split["queries"], split["truth"], strict=True))[:4]:
        support = retriever.support(query, truth, max_rank=max_rank, method=method, k=2)
        out.append(
            {
                "condition": truth,
                "query": query,
                "status": support.status,
                "rank": support.rank,
                "passages": [
                    {
                        "source": h.chunk.source,
                        "title": h.chunk.title,
                        "section": h.chunk.section,
                        "excerpt": " ".join(h.chunk.text.split()[:45]) + " ...",
                        "attribution": h.chunk.attribution,
                    }
                    for h in support.hits
                ],
            }
        )
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 4 retrieval evaluation")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    out = evaluate_retrieval(load_retrieval_config(args.config))
    print(f"Report written to {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
