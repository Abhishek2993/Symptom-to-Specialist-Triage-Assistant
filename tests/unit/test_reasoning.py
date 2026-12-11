"""Hybrid assessment, LLM-only parsing, answers-to-text and the Phase 5 evaluation helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from hypothesis import given, settings
from hypothesis import strategies as st

from triage.data.ddxplus import DDXPlusRelease
from triage.domain import Specialist, Urgency
from triage.evaluation.annotation import cohen_kappa, score
from triage.evaluation.llm_eval import Phase5Config, summarise_explanations
from triage.evaluation.llm_report import render
from triage.explain.explainer import Citation, Explanation, Warning
from triage.knowledge.conditions import load_condition_map
from triage.paths import REPO_ROOT
from triage.reasoning.answers import (
    complaint_chain,
    known_answers,
    risk_factor_phrases,
    symptom_phrases,
)
from triage.reasoning.hybrid import (
    CandidatePolicy,
    assess,
    escalate,
    select_candidates,
)
from triage.reasoning.llm_only import llm_only_request, parse_llm_only
from triage.urgency.policy import RiskThresholds, class_levels, model_urgency

CONDITION_MAP = load_condition_map()
CLASSES = [c.name for c in CONDITION_MAP.conditions]
LEVELS = class_levels(CLASSES, CONDITION_MAP)
THRESHOLDS = RiskThresholds(emergency=0.1, urgent=0.5)
CITE = Citation("S1", "c1", "T", "S", "u", "public-domain", "a")


def explanation(warned: bool = False) -> Explanation:
    return Explanation(
        "URTI", "explained", 1, (CITE,), warning=Warning("q", CITE) if warned else None
    )


class StubExplainer:
    def __init__(self, warned: bool = False) -> None:
        self.warned = warned
        self.calls: list[str] = []

    def explain(self, condition: str, symptoms: Any, risk_factors: Any = ()) -> Explanation:
        self.calls.append(condition)
        return explanation(self.warned)


def probs_for(name: str, p: float = 0.9) -> np.ndarray:
    probs = np.full(len(CLASSES), (1 - p) / (len(CLASSES) - 1))
    probs[CLASSES.index(name)] = p
    return probs


# ---------------------------------------------------------------------- candidates & escalation


def test_select_candidates() -> None:
    probs = np.zeros(len(CLASSES))
    probs[[0, 1, 2, 3, 4]] = [0.5, 0.2, 0.1, 0.06, 0.04]
    picked = select_candidates(probs, CLASSES, CandidatePolicy(max_candidates=4))
    assert [c.condition for c in picked] == CLASSES[:4]
    assert len(select_candidates(probs_for("URTI", 0.99), CLASSES)) == 1


def test_escalate_is_one_level_and_capped() -> None:
    assert escalate(Urgency.ROUTINE, [explanation(True)]) == Urgency.URGENT
    assert escalate(Urgency.URGENT, [explanation(True)]) == Urgency.EMERGENCY
    assert escalate(Urgency.EMERGENCY, [explanation(True)]) == Urgency.EMERGENCY
    assert escalate(Urgency.ROUTINE, [explanation(False)]) == Urgency.ROUTINE


def test_red_flag_emergency_short_circuits() -> None:
    stub = StubExplainer()
    result = assess(
        probs_for("URTI"),
        CLASSES,
        LEVELS,
        THRESHOLDS,
        CONDITION_MAP,
        Urgency.EMERGENCY,
        explainer=stub,  # type: ignore[arg-type]
    )
    assert result.urgency == Urgency.EMERGENCY and result.short_circuited
    assert result.specialist == Specialist.EMERGENCY_MEDICINE and stub.calls == []


def test_assess_explains_candidates_and_routes_specialist() -> None:
    stub = StubExplainer()
    result = assess(
        probs_for("URTI"),
        CLASSES,
        LEVELS,
        THRESHOLDS,
        CONDITION_MAP,
        None,
        explainer=stub,
        symptoms=["a cough"],  # type: ignore[arg-type]
    )
    assert stub.calls == ["URTI"] and result.urgency == Urgency.ROUTINE
    assert result.specialist == CONDITION_MAP.by_name()["URTI"].primary_specialist
    assert not result.llm_escalated


@settings(max_examples=150, deadline=None)
@given(
    weights=st.lists(st.floats(0.0, 1.0), min_size=len(CLASSES), max_size=len(CLASSES)),
    flag=st.sampled_from([None, Urgency.ROUTINE, Urgency.URGENT, Urgency.EMERGENCY]),
    warned=st.booleans(),
)
def test_llm_can_only_raise_urgency_by_one_level(
    weights: list[float], flag: Urgency | None, warned: bool
) -> None:
    probs = np.asarray(weights) + 1e-6
    probs = probs / probs.sum()
    result = assess(
        probs,
        CLASSES,
        LEVELS,
        THRESHOLDS,
        CONDITION_MAP,
        flag,
        explainer=StubExplainer(warned),  # type: ignore[arg-type]
    )
    without = assess(probs, CLASSES, LEVELS, THRESHOLDS, CONDITION_MAP, flag)
    model = Urgency(int(model_urgency(probs[None, :], LEVELS, THRESHOLDS)[0]))
    base = max(model, flag) if flag is not None else model
    assert result.urgency >= base  # never lower than rules and classifier
    assert result.urgency <= min(base + 1, Urgency.EMERGENCY)  # at most one level up
    assert without.urgency == base
    if result.urgency < Urgency.EMERGENCY:  # specialist is the classifier's unless escalated
        assert result.specialist == without.specialist


# ---------------------------------------------------------------------- LLM only


def test_parse_llm_only() -> None:
    names = ["URTI", "Pneumonia"]
    ok = parse_llm_only(json.dumps({"conditions": ["URTI", "Made up"], "urgency": "URGENT"}), names)
    assert ok.ok and ok.conditions == ("URTI",) and ok.urgency == Urgency.URGENT
    assert parse_llm_only("nope", names).error == "invalid_json"
    assert parse_llm_only('{"conditions": ["X"], "urgency": "URGENT"}', names).error == (
        "no_valid_condition"
    )
    bad = parse_llm_only('{"conditions": ["URTI"], "urgency": "SOON"}', names)
    assert bad.error == "invalid_urgency" and bad.conditions == ("URTI",)


# ---------------------------------------------------------------------- answers in words


def test_known_answers(mini_release: DDXPlusRelease) -> None:
    patient = next(mini_release.patients("train"))
    assert patient.pathology == "URTI"
    names = [*complaint_chain(mini_release, "E_55"), "E_201", "E_66", "E_56", "E_204"]
    assert names[:2] == ["E_53", "E_55"]
    answers = {a.evidence: a for a in known_answers(patient, mini_release, names)}
    assert answers["E_201"].value == "yes" and answers["E_66"].value == "no"
    assert answers["E_56"].value == "4 out of 10"
    assert answers["E_55"].positive and "," in answers["E_55"].value
    assert not answers["E_204"].positive and answers["E_204"].antecedent
    symptoms = symptom_phrases(list(answers.values()))
    assert "a cough" in symptoms and all("traveled" not in s for s in symptoms)
    assert risk_factor_phrases(list(answers.values())) == []
    request = llm_only_request(patient.age, patient.sex, list(answers.values()), ["URTI"])
    assert "Do you have a cough? yes" in request.messages[1].content


# ---------------------------------------------------------------------- evaluation helpers


def _record(
    status: str, sentences: list[tuple[bool, str | None, float]], true: bool
) -> dict[str, Any]:
    return {
        "patient": 0,
        "condition": "URTI",
        "status": status,
        "is_true_condition": true,
        "attempts": 1 if sentences else 0,
        "notes": ["weak_support"] if status == "insufficient" and not sentences else [],
        "sentences": [
            {
                "text": "t",
                "sources": ["S1"],
                "kept": k,
                "reason": r,
                "entailment": e,
                "contradiction": 0.6 if e < 0.5 else 0.0,
            }
            for k, r, e in sentences
        ],
        "citations": [],
        "matched_symptoms": [],
        "warning": None,
        "warning_rejected": None,
        "llm_seconds": 3.0 if sentences else None,
        "support_rank": 1,
    }


def test_summarise_explanations() -> None:
    records = [
        _record("explained", [(True, None, 0.9), (False, "not_entailed", 0.1)], True),
        _record("insufficient", [], False),
    ]
    summary = summarise_explanations(records, 0.5)
    assert summary["status"] == {"explained": 1, "insufficient": 1}
    assert summary["insufficient_reasons"] == {"weak_support": 1}
    assert summary["raw_entailed"] == 0.5 and summary["raw_contradicted"] == 0.5
    assert summary["removed_by_reason"] == {"not_entailed": 1}
    assert summary["explained_true_condition"] == 1.0


def test_report_renders() -> None:
    est = {"value": 0.1, "low": 0.0, "high": 0.2, "n": 10}
    arm = {
        k: est
        for k in (
            "top1",
            "top3",
            "under",
            "dangerous_under",
            "emergency_sensitivity",
            "over",
            "specialist_match",
        )
    }
    records = [_record("explained", [(True, None, 0.9)], True)]
    payload = {
        "name": "t",
        "split": "validate",
        "n_patients": 10,
        "max_questions": 12,
        "mean_answers_known": 14.0,
        "reference_counts": [5, 3, 2],
        "arms": {name: dict(arm) for name in ("classical", "llm_only", "hybrid")},
        "llm_only_errors": {},
        "llm_only_seconds": {"mean": 1.0},
        "escalation": {
            "patients_escalated": 0,
            "level_changed_vs_classical_rules": 0,
            "changed_and_now_over_triaged": 0,
            "changed_and_was_under_triaged": 0,
        },
        "explanations": summarise_explanations(records, 0.5),
        "llm": {"model": "m", "provider": "ollama", "local": True, "model_digest": "d"},
        "model_source": {},
        "nli": {"repo": "r", "revision": "abcdefgh"},
        "prompts": {"explain": "e", "llm_only": "l"},
        "settings": {"entailment_threshold": 0.5, "min_probability": 0.05, "max_candidates": 4},
        "cache": {"hits": 0, "new_calls": 1},
        "evaluation_provenance": {"synthetic_data": False},
    }
    text = render(payload, records)
    assert "Development run" in text and "| Classical (LightGBM) |" in text


def test_annotation_scoring(tmp_path: Path) -> None:
    (tmp_path / "key.json").write_text(
        json.dumps({f"A{i}": {"entailment": e} for i, e in enumerate([0.9, 0.9, 0.1, 0.1])})
    )
    rows = ["id,condition,sentence,cited_passages,label,notes"] + [
        f"A{i},c,s,p,{label},"
        for i, label in enumerate(["supported", "partial", "unsupported", ""])
    ]
    (tmp_path / "sheet.csv").write_text("\n".join(rows) + "\n")
    result = score(tmp_path)
    assert result.n == 3 and result.human_supported == pytest.approx(1 / 3)
    assert result.agreement == pytest.approx(2 / 3)
    assert cohen_kappa([True, False], [True, False]) == 1.0
    assert cohen_kappa([], []) is None
    other = tmp_path / "other_key.json"
    other.write_text(json.dumps({f"A{i}": {"entailment": 0.9} for i in range(4)}))
    rescored = score(tmp_path, key_path=other)
    assert rescored.nli_supported == 1.0 and rescored.agreement == pytest.approx(1 / 3)


def test_checker_v2_config_differs_only_in_name_and_output() -> None:
    base = yaml.safe_load((REPO_ROOT / "configs" / "phase5.yaml").read_text())
    v2 = yaml.safe_load((REPO_ROOT / "configs" / "phase5_checker_v2.yaml").read_text())
    changed = {k for k in base.keys() | v2.keys() if base.get(k) != v2.get(k)}
    assert changed == {"name", "report_dir"}


def test_shipped_phase5_config() -> None:
    raw = yaml.safe_load((REPO_ROOT / "configs" / "phase5.yaml").read_text())
    config = Phase5Config.model_validate(raw)
    assert config.llm.provider == "ollama" and config.llm.endpoint.startswith("http://127.0.0.1")
    phase4 = json.loads((REPO_ROOT / "eval/reports/phase4/metrics.json").read_text())["chosen"]
    assert (config.retrieval_method, config.max_rank) == (phase4["method"], phase4["max_rank"])
