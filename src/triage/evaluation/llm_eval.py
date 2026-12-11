"""Phase 5 evaluation: LLM explanations, faithfulness, and the classical / LLM / hybrid ablation.

Protocol: docs/EVALUATION.md §3c (fixed before the test run). For each sampled patient:

1. Red-flag screening and the 12-question information-gain questionnaire, exactly as in
   Phase 3 (same sample, same seeds: the trajectories are identical).
2. **Classical:** the Phase 2 LightGBM model on the answers; urgency by the risk policy.
3. **LLM only:** the LLM sees age, sex and the same answers in DDXPlus's wording and picks
   3 conditions and an urgency (``triage.reasoning.llm_only``).
4. **Hybrid:** classical differential and urgency, red flags, retrieval-grounded explanations
   for the candidates, and at most one level of verified LLM escalation.

Each arm is reported with and without the red-flag rules. Every LLM call goes through a cache
(``data/cache/llm``) keyed by model digest and request, so the run is resumable and
re-running it reproduces the same outputs.

``--dev N`` runs on N *validation* patients instead and writes to ``<report_dir>/dev``: used to
develop prompts and guards without looking at test patients.

Usage::

    python -m triage.evaluation.llm_eval --config configs/phase5.yaml [--dev 20]
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import yaml
from pydantic import BaseModel, ConfigDict, Field

from triage.corpus.build import CHUNKS_FILE
from triage.corpus.chunks import read_chunks
from triage.corpus.manifest import load_manifest
from triage.data.ddxplus import DDXPlusRelease
from triage.data.synthetic import is_synthetic
from triage.domain import Specialist, Urgency
from triage.evaluation import metrics as m
from triage.evaluation.interactive import NO_FLAG, _screen
from triage.evaluation.run import load_models
from triage.explain.explainer import Explainer, ExplainerSettings, Explanation
from triage.explain.nli import DEFAULT_REPO, DEFAULT_REVISION, PREMISES_VERSION, OnnxNLI
from triage.explain.prompts import EXPLAIN_PROMPT_VERSION
from triage.features.encoding import FeatureSpace
from triage.knowledge.conditions import load_condition_map
from triage.llm.cache import CachedClient
from triage.llm.factory import LLMSettings, build_client
from triage.models.calibration import CalibratedModel
from triage.models.naive_bayes import NaiveBayes
from triage.paths import REPO_ROOT
from triage.pipeline import provenance
from triage.pipeline.config import load_config
from triage.pipeline.train import METADATA_FILE, load_patients
from triage.questionnaire.engine import EIGPolicy, InformationGain, QuestionSpace, StopRule, run
from triage.reasoning.answers import (
    complaint_chain,
    known_answers,
    risk_factor_phrases,
    symptom_phrases,
)
from triage.reasoning.hybrid import CandidatePolicy, escalate, select_candidates
from triage.reasoning.llm_only import LLM_ONLY_PROMPT_VERSION, llm_only_request, parse_llm_only
from triage.redflags.ddxplus_map import RedFlagMap
from triage.redflags.rules import load_ruleset
from triage.retrieval.embedding import FastEmbedder, cached_passage_embeddings
from triage.retrieval.retriever import Method, Retriever
from triage.specialist import recommend_specialists, reference_specialist
from triage.urgency.policy import class_levels, model_urgency

IntArray = npt.NDArray[np.int64]
ARMS = (
    "classical",
    "classical_rules",
    "llm_only",
    "llm_only_rules",
    "hybrid_no_rules",
    "hybrid",
)
HUMAN_LABELS = ("supported", "partial", "unsupported")


class Phase5Config(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z0-9_-]+$")
    seed: int
    pipeline_config: Path
    corpus_dir: Path
    report_dir: Path
    cache_dir: Path
    classifier: Literal["lightgbm", "naive_bayes"] = "lightgbm"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    retrieval_method: Method = "hybrid"
    max_rank: int = Field(default=10, ge=1)
    passages: int = Field(default=3, ge=1, le=5)
    llm: LLMSettings
    model_source: dict[str, str] = Field(default_factory=dict)
    nli_repo: str = DEFAULT_REPO
    nli_revision: str = DEFAULT_REVISION
    entailment_threshold: float = Field(default=0.5, gt=0, lt=1)
    n_patients: int = Field(default=300, ge=1)
    max_questions: int = Field(default=12, ge=0)
    max_candidates: int = Field(default=4, ge=1)
    min_probability: float = Field(default=0.05, ge=0, lt=1)
    annotation_sentences: int = Field(default=100, ge=0)
    bootstrap_resamples: int = Field(default=1000, ge=10)

    def resolve(self, path: Path) -> Path:
        return path if path.is_absolute() else REPO_ROOT / path

    @property
    def sha256(self) -> str:
        import hashlib

        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


def load_phase5_config(path: Path) -> Phase5Config:
    with path.open(encoding="utf-8") as handle:
        return Phase5Config.model_validate(yaml.safe_load(handle))


# ---------------------------------------------------------------------- metrics helpers


def _triage(predicted: IntArray, reference: IntArray, resamples: int, seed: int) -> dict[str, Any]:
    ind = m.triage_indicators(predicted, reference)
    out: dict[str, Any] = {
        name: asdict(m.bootstrap_mean(values, n_resamples=resamples, seed=seed))
        for name, values in (
            ("under", ind.under),
            ("dangerous_under", ind.dangerous_under),
            ("emergency_sensitivity", ind.emergency_hit),
            ("over", ind.over),
        )
    }
    out["confusion"] = m.urgency_confusion(predicted, reference).tolist()
    return out


def _ci(values: npt.NDArray[Any], resamples: int, seed: int) -> dict[str, float | int]:
    return asdict(m.bootstrap_mean(values.astype(np.float64), n_resamples=resamples, seed=seed))


def _explanation_record(e: Explanation, patient_index: int, truth: str) -> dict[str, Any]:
    record = asdict(e)
    record["patient"] = patient_index
    record["is_true_condition"] = e.condition == truth
    return record


# ---------------------------------------------------------------------- the run


def evaluate_llm(config: Phase5Config, *, dev: int | None = None, log: bool = True) -> Path:
    started = time.perf_counter()

    def say(message: str) -> None:
        if log:
            print(f"[{time.perf_counter() - started:7.1f}s] {message}", flush=True)

    pc = load_config(config.resolve(config.pipeline_config))
    qc = pc.questionnaire
    artifacts = pc.resolve(pc.artifacts_dir)
    meta = json.loads((artifacts / METADATA_FILE).read_text())
    data_dir = pc.resolve(pc.data_dir)
    release = DDXPlusRelease.from_dir(data_dir)
    space = FeatureSpace(release)
    if space.fingerprint() != meta["feature_fingerprint"]:
        raise RuntimeError("feature layout differs from the one the models were trained on")
    classes = list(space.classes)
    condition_map = load_condition_map()
    levels = class_levels(classes, condition_map)
    models = load_models(artifacts, space, meta)
    model, thresholds = models[config.classifier]
    nb_model, _ = models["naive_bayes"]
    assert isinstance(nb_model, CalibratedModel) and isinstance(nb_model.model, NaiveBayes)  # noqa: S101
    questions = QuestionSpace(space)
    policy = EIGPolicy(InformationGain(nb_model.model, questions, mc_samples=qc.mc_samples))
    ruleset = load_ruleset()
    redflag_map = RedFlagMap(space, ruleset.vocabulary, pc.resolve(qc.redflag_map))

    # ---- sample: the Phase 3 sample (test) or validation patients (dev)
    if dev is None:
        split = "test"
        adults = load_patients(release, "test", None, adults_only=True)
        rng = np.random.default_rng([pc.seed, 3])
        phase3 = np.sort(
            rng.choice(len(adults), size=min(qc.n_patients, len(adults)), replace=False)
        )
        sub = np.sort(
            np.random.default_rng([config.seed, 1]).choice(
                len(phase3), size=min(config.n_patients, len(phase3)), replace=False
            )
        )
        indices = phase3[sub]
        out_dir = config.resolve(config.report_dir)
    else:
        split = "validate"
        adults = load_patients(release, "validate", None, adults_only=True)
        indices = np.sort(
            np.random.default_rng([config.seed, 2]).choice(len(adults), size=dev, replace=False)
        )
        out_dir = config.resolve(config.report_dir) / "dev"
    patients = [adults[int(i)] for i in indices]
    say(f"{len(patients)} {split} adults sampled")

    complete = space.encode_patients(patients)
    labels = space.labels(patients)
    reference = levels[labels]
    flag_levels, _, fired = _screen(ruleset, redflag_map.complete_answers(complete))

    # ---- retrieval, NLI, LLM
    corpus_dir = config.resolve(config.corpus_dir)
    chunks = read_chunks(corpus_dir / CHUNKS_FILE)
    embedder = FastEmbedder(config.embedding_model)
    embeddings = cached_passage_embeddings(
        embedder, [c.for_retrieval() for c in chunks], corpus_dir / "embeddings"
    )
    retriever = Retriever(chunks, embedder, embeddings)
    aliases = {
        c.name: [t.title for t in c.medlineplus if t.fit == "specific"]
        for c in load_manifest().conditions
    }
    nli = OnnxNLI(config.nli_repo, config.nli_revision)
    llm = CachedClient(build_client(config.llm), config.resolve(config.cache_dir))
    info = llm.info
    if info.model_digest is None:
        raise RuntimeError(f"LLM {config.llm.model!r} is not available at {config.llm.endpoint}")
    explainer = Explainer(
        retriever,
        llm,
        nli,
        ExplainerSettings(
            method=config.retrieval_method,
            max_rank=config.max_rank,
            passages=config.passages,
            entailment_threshold=config.entailment_threshold,
            seed=config.llm.seed,
        ),
        aliases,
    )
    candidate_policy = CandidatePolicy(config.max_candidates, config.min_probability)
    say(f"LLM {info.model} ({info.model_digest[:12]}), NLI and {len(chunks):,} passages ready")

    n = len(patients)
    probs = np.zeros((n, len(classes)))
    llm_levels = np.full(n, int(Urgency.ROUTINE), dtype=np.int64)
    llm_ok = np.zeros(n, dtype=np.bool_)
    llm_top1 = np.zeros(n, dtype=np.bool_)
    llm_top3 = np.zeros(n, dtype=np.bool_)
    llm_first: list[str | None] = []
    llm_errors: Counter[str] = Counter()
    llm_only_seconds: list[float] = []
    escalation = np.zeros(n, dtype=np.bool_)
    explanations: list[dict[str, Any]] = []
    n_answers: list[int] = []
    for i, patient in enumerate(patients):
        trajectory = run(
            questions,
            policy,
            complete[i],
            patient.initial_evidence,
            np.random.default_rng([pc.seed, int(indices[i])]),
            StopRule(max_questions=config.max_questions),
        )
        row = trajectory.rows[-1]
        probs[i] = model.predict_proba(row[None, :])[0]
        answers = known_answers(
            patient, release, complaint_chain(release, patient.initial_evidence) + trajectory.asked
        )
        n_answers.append(len(answers))

        # LLM only
        response = llm.generate(
            llm_only_request(patient.age, patient.sex, answers, classes, seed=config.llm.seed)
        )
        llm_only_seconds.append(response.seconds)
        result = parse_llm_only(response.text, classes)
        llm_first.append(result.conditions[0] if result.conditions else None)
        if result.ok and result.urgency is not None:
            llm_ok[i] = True
            llm_levels[i] = int(result.urgency)
        else:
            llm_errors[result.error or "unknown"] += 1
        llm_top1[i] = bool(result.conditions) and result.conditions[0] == patient.pathology
        llm_top3[i] = patient.pathology in result.conditions[:3]

        # hybrid: explain the classifier's candidates
        symptoms = symptom_phrases(answers)
        risks = risk_factor_phrases(answers)
        found = [
            explainer.explain(c.condition, symptoms, risks)
            for c in select_candidates(probs[i], classes, candidate_policy)
        ]
        explanations += [_explanation_record(e, i, patient.pathology) for e in found]
        escalation[i] = escalate(Urgency.ROUTINE, found) > Urgency.ROUTINE
        if (i + 1) % 10 == 0 or i + 1 == n:
            say(f"{i + 1}/{n} patients (cache {llm.hits} hits, {llm.misses} new calls)")

    # ---- triage arms
    model_levels = model_urgency(probs, levels, thresholds)
    flags = np.where(flag_levels == NO_FLAG, int(Urgency.ROUTINE), flag_levels)

    def bump(base: IntArray) -> IntArray:
        return np.where(escalation, np.minimum(base + 1, int(Urgency.EMERGENCY)), base)

    arm_levels: dict[str, IntArray] = {
        "classical": model_levels,
        "classical_rules": np.maximum(model_levels, flags),
        "llm_only": llm_levels,
        "llm_only_rules": np.maximum(llm_levels, flags),
        "hybrid_no_rules": bump(model_levels),
        "hybrid": bump(np.maximum(model_levels, flags)),
    }
    truth_specialist = [reference_specialist(p.pathology, condition_map) for p in patients]
    by_name = condition_map.by_name()
    resamples, seed = config.bootstrap_resamples, config.seed
    arms: dict[str, Any] = {}
    for arm, predicted in arm_levels.items():
        if arm.startswith("llm_only"):
            specialists = [
                Specialist.EMERGENCY_MEDICINE
                if lvl == Urgency.EMERGENCY
                else (by_name[first].primary_specialist if first else Specialist.GENERAL_PHYSICIAN)
                for lvl, first in zip(predicted, llm_first, strict=True)
            ]
            top1, top3 = llm_top1, llm_top3
        else:
            specialists = recommend_specialists(probs, predicted, classes, condition_map)
            top1 = m.top_k_hits(probs, labels, 1)
            top3 = m.top_k_hits(probs, labels, 3)
        match = np.array([s == t for s, t in zip(specialists, truth_specialist, strict=True)])
        arms[arm] = {
            "top1": _ci(top1, resamples, seed),
            "top3": _ci(top3, resamples, seed),
            "specialist_match": _ci(match, resamples, seed),
        } | _triage(predicted, reference, resamples, seed)
    answered = llm_ok
    arms["llm_only"]["answered_only"] = (
        _triage(llm_levels[answered], reference[answered], resamples, seed)
        if answered.any()
        else {}
    )

    changed = arm_levels["hybrid"] != arm_levels["classical_rules"]
    escalation_effect = {
        "patients_escalated": int(escalation.sum()),
        "level_changed_vs_classical_rules": int(changed.sum()),
        "changed_and_now_over_triaged": int((changed & (arm_levels["hybrid"] > reference)).sum()),
        "changed_and_was_under_triaged": int(
            (changed & (arm_levels["classical_rules"] < reference)).sum()
        ),
    }

    payload = {
        "name": config.name,
        "split": split,
        "n_patients": n,
        "max_questions": config.max_questions,
        "mean_answers_known": float(np.mean(n_answers)),
        "classifier": config.classifier,
        "reference_counts": np.bincount(reference, minlength=3).tolist(),
        "share_red_flag_emergency": float((flag_levels == int(Urgency.EMERGENCY)).mean()),
        "arms": arms,
        "llm_only_errors": dict(llm_errors),
        "llm_only_seconds": _summary(llm_only_seconds),
        "escalation": escalation_effect,
        "explanations": summarise_explanations(explanations, config.entailment_threshold),
        "llm": asdict(info),
        "model_source": config.model_source,
        "nli": {
            "repo": config.nli_repo,
            "revision": config.nli_revision,
            "premises": PREMISES_VERSION,
        },
        "prompts": {"explain": EXPLAIN_PROMPT_VERSION, "llm_only": LLM_ONLY_PROMPT_VERSION},
        "settings": {
            "retrieval_method": config.retrieval_method,
            "max_rank": config.max_rank,
            "passages": config.passages,
            "entailment_threshold": config.entailment_threshold,
            "max_candidates": config.max_candidates,
            "min_probability": config.min_probability,
        },
        "cache": {"hits": llm.hits, "new_calls": llm.misses},
        "evaluation_provenance": provenance.collect(
            config_sha256=config.sha256,
            data_lock=pc.resolve(pc.lock_file) if pc.lock_file else None,
            synthetic=is_synthetic(data_dir),
        ),
        "red_flag_rules_fired": dict(Counter(r for ids in fired for r in ids).most_common()),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "explanations.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in explanations), encoding="utf-8"
    )
    if dev is None:
        write_annotation_sheet(explanations, out_dir / "annotation", config)
    from triage.evaluation.llm_report import write_llm_report

    write_llm_report(payload, explanations, out_dir)
    say(f"report written to {out_dir}")
    return out_dir


def _summary(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {}
    ordered = sorted(values)
    return {
        "mean": float(statistics.fmean(ordered)),
        "median": float(statistics.median(ordered)),
        "p95": float(ordered[min(len(ordered) - 1, int(0.95 * len(ordered)))]),
        "total": float(sum(ordered)),
    }


def summarise_explanations(records: Sequence[dict[str, Any]], threshold: float) -> dict[str, Any]:
    status = Counter(r["status"] for r in records)
    insufficient_why = Counter(
        "weak_support" if "weak_support" in r["notes"] else "all_sentences_removed"
        for r in records
        if r["status"] == "insufficient"
    )
    called = [r for r in records if r["attempts"] > 0]
    sentences = [s for r in called for s in r["sentences"]]
    checked = [s for s in sentences if s["entailment"] is not None]
    entail = np.array([s["entailment"] >= threshold for s in checked], dtype=np.float64)
    # contradicted = not entailed AND some premise contradicts it (max contradiction over many
    # windows is noisy for sentences another window entails)
    contra = np.array(
        [s["contradiction"] >= 0.5 and s["entailment"] < threshold for s in checked],
        dtype=np.float64,
    )
    removed = Counter(s["reason"] for s in sentences if not s["kept"])
    kept_per = [sum(s["kept"] for s in r["sentences"]) for r in called]
    true_records = [r for r in records if r["is_true_condition"]]
    other_records = [r for r in records if not r["is_true_condition"]]
    proposed = [r for r in called if r["warning"] is not None or r["warning_rejected"]]
    return {
        "candidates": len(records),
        "candidates_per_patient": len(records) / max(1, len({r["patient"] for r in records})),
        "status": dict(status),
        "insufficient_reasons": dict(insufficient_why),
        "llm_calls": len(called),
        "sentences_written": len(sentences),
        "sentences_kept": int(sum(s["kept"] for s in sentences)),
        "removed_by_reason": dict(removed),
        "raw_entailed": float(entail.mean()) if len(entail) else None,
        "raw_contradicted": float(contra.mean()) if len(contra) else None,
        "n_checked": len(checked),
        "explanations_fully_kept": float(
            np.mean([all(s["kept"] for s in r["sentences"]) for r in called if r["sentences"]])
        )
        if called
        else None,
        "kept_sentences_mean": float(np.mean(kept_per)) if kept_per else None,
        "explained_true_condition": float(
            np.mean([r["status"] == "explained" for r in true_records])
        )
        if true_records
        else None,
        "explained_other_candidates": float(
            np.mean([r["status"] == "explained" for r in other_records])
        )
        if other_records
        else None,
        "matched_symptoms_mean": float(np.mean([len(r["matched_symptoms"]) for r in called]))
        if called
        else None,
        "warnings_proposed": len(proposed),
        "warnings_accepted": sum(r["warning"] is not None for r in called),
        "warning_rejections": dict(
            Counter(r["warning_rejected"] for r in proposed if r["warning_rejected"])
        ),
        "llm_seconds": _summary([r["llm_seconds"] for r in called if r["llm_seconds"]]),
        "attempts_over_one": sum(r["attempts"] > 1 for r in called),
    }


def write_annotation_sheet(
    records: Sequence[dict[str, Any]], directory: Path, config: Phase5Config
) -> None:
    """A blind sample of sentences for a human to label; the NLI verdicts go to a key file."""
    pool = [
        (r, j, s)
        for r in records
        for j, s in enumerate(r["sentences"])
        if s["entailment"] is not None
    ]
    if not pool or config.annotation_sentences == 0:
        return
    rng = np.random.default_rng([config.seed, 7])
    pick = rng.choice(len(pool), size=min(config.annotation_sentences, len(pool)), replace=False)
    directory.mkdir(parents=True, exist_ok=True)
    key: dict[str, Any] = {}
    with (directory / "sheet.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "condition", "sentence", "cited_passages", "label", "notes"])
        for k, idx in enumerate(sorted(int(x) for x in pick)):
            record, j, sentence = pool[idx]
            cited = {c["label"]: c for c in record["citations"]}
            passages = "\n\n".join(
                f"[{label}] {cited[label]['title']} / {cited[label]['section']}: "
                + _chunk_text(cited[label]["chunk_id"], config)
                for label in sentence["sources"]
                if label in cited
            )
            sid = f"A{k + 1:03d}"
            writer.writerow([sid, record["condition"], sentence["text"], passages, "", ""])
            key[sid] = {
                "patient": record["patient"],
                "sentence_index": j,
                "entailment": sentence["entailment"],
                "contradiction": sentence["contradiction"],
                "kept": sentence["kept"],
                "reason": sentence["reason"],
            }
    (directory / "key.json").write_text(json.dumps(key, indent=1), encoding="utf-8")
    (directory / "README.md").write_text(_ANNOTATION_README, encoding="utf-8")


_CHUNK_TEXT: dict[str, str] = {}


def _chunk_text(chunk_id: str, config: Phase5Config) -> str:
    if not _CHUNK_TEXT:
        for chunk in read_chunks(config.resolve(config.corpus_dir) / CHUNKS_FILE):
            _CHUNK_TEXT[chunk.id] = chunk.text
    return _CHUNK_TEXT.get(chunk_id, "")


_ANNOTATION_README = """\
# Faithfulness annotation (blind)

`sheet.csv` holds a random sample of explanation sentences the LLM wrote, with the passages it
cited. It does **not** show whether the automatic checks kept or removed a sentence; that is in
`key.json` and is only used when scoring. Keep it closed while annotating.

For each row, fill in `label` with one of:

- `supported`: everything the sentence says is stated in the cited passages (paraphrase is fine).
- `partial`: part of it is stated, part is not (e.g. an added detail).
- `unsupported`: the main claim is not in the cited passages, or contradicts them.

Judge only against the cited passages, not against your own medical knowledge. Use `notes` for
anything unclear. Then score it:

    uv run python -m triage.evaluation.annotation eval/reports/phase5/annotation

This reports the human faithfulness rate and the agreement (Cohen's kappa) between the human
labels and the NLI check.
"""


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "phase5.yaml")
    parser.add_argument("--dev", type=int, default=None, help="N validation patients instead")
    args = parser.parse_args(argv)
    out = evaluate_llm(load_phase5_config(args.config), dev=args.dev)
    print(f"Report written to {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
