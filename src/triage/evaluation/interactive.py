"""Interactive evaluation: simulated patients go through the whole triage flow.

For each sampled test adult:

1. **Red-flag screening.** Answered from the patient's complete record through
   ``knowledge/ddxplus_redflag_map.yaml``; findings with no DDXPlus equivalent are answered "no".
2. **Adaptive questionnaire.** Starts from age, sex and the chief complaint (DDXPlus
   ``INITIAL_EVIDENCE``), then asks up to ``max_questions`` questions chosen by a policy,
   answered truthfully from the record.
3. **After every question:** the Phase 2 models give a differential, the urgency policy maps it
   to a level, and the final urgency is max(model, red flags).

Policies are compared on the same patients with the same models. This replaces the random
masking of Phase 2 with the questionnaire itself, so these are the headline numbers.

Usage::

    python -m triage.evaluation.interactive --config configs/phase2.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from triage.data.ddxplus import DDXPlusRelease
from triage.data.synthetic import is_synthetic
from triage.domain import Urgency
from triage.evaluation import metrics as m
from triage.evaluation.interactive_report import write_interactive_report
from triage.evaluation.run import MODEL_LABELS, load_models
from triage.features.encoding import FeatureSpace
from triage.knowledge.conditions import load_condition_map
from triage.models.calibration import CalibratedModel
from triage.models.naive_bayes import NaiveBayes
from triage.pipeline import provenance
from triage.pipeline.config import PipelineConfig, load_config
from triage.pipeline.train import METADATA_FILE, load_patients
from triage.questionnaire.engine import (
    EIGPolicy,
    FixedOrderPolicy,
    InformationGain,
    Policy,
    QuestionSpace,
    RandomPolicy,
    StopRule,
    run,
)
from triage.redflags.ddxplus_map import RedFlagMap
from triage.redflags.logic import AnswerValue
from triage.redflags.rules import RuleSet, load_ruleset
from triage.redflags.screening import run_screening
from triage.redflags.vocabulary import Finding
from triage.urgency.policy import class_levels, combine, model_urgency

NO_FLAG = -1


def _screen(
    ruleset: RuleSet, answers: list[dict[str, AnswerValue]]
) -> tuple[npt.NDArray[np.int64], list[int], list[list[str]]]:
    levels: list[int] = []
    steps: list[int] = []
    fired: list[list[str]] = []
    for record in answers:

        def oracle(finding: Finding, r: dict[str, AnswerValue] = record) -> AnswerValue:
            return r[finding.id]

        result = run_screening(ruleset, oracle)
        urgency = result.assessment.urgency
        levels.append(NO_FLAG if urgency is None else int(urgency))
        steps.append(result.questions_asked)
        fired.append([rule.id for rule in result.assessment.fired])
    return np.array(levels, dtype=np.int64), steps, fired


def _triage(predicted: npt.NDArray[np.int64], reference: npt.NDArray[np.int64]) -> dict[str, float]:
    ind = m.triage_indicators(predicted, reference)
    return {
        "under": float(ind.under.mean()),
        "dangerous_under": float(ind.dangerous_under.mean()),
        "emergency_sensitivity": float(ind.emergency_hit.mean())
        if len(ind.emergency_hit)
        else float("nan"),
        "over": float(ind.over.mean()),
    }


def _with_ci(
    predicted: npt.NDArray[np.int64], reference: npt.NDArray[np.int64], resamples: int, seed: int
) -> dict[str, Any]:
    ind = m.triage_indicators(predicted, reference)
    return {
        name: asdict(m.bootstrap_mean(values, n_resamples=resamples, seed=seed))
        for name, values in (
            ("under", ind.under),
            ("dangerous_under", ind.dangerous_under),
            ("emergency_sensitivity", ind.emergency_hit),
            ("over", ind.over),
        )
    } | {"confusion": m.urgency_confusion(predicted, reference).tolist()}


def evaluate_interactive(config: PipelineConfig, *, log: bool = True) -> Path:
    started = time.perf_counter()

    def say(message: str) -> None:
        if log:
            print(f"[{time.perf_counter() - started:7.1f}s] {message}", flush=True)

    qc = config.questionnaire
    artifacts = config.resolve(config.artifacts_dir)
    meta = json.loads((artifacts / METADATA_FILE).read_text())
    data_dir = config.resolve(config.data_dir)
    release = DDXPlusRelease.from_dir(data_dir)
    space = FeatureSpace(release)
    if space.fingerprint() != meta["feature_fingerprint"]:
        raise RuntimeError("feature layout differs from the one the models were trained on")
    condition_map = load_condition_map()
    levels = class_levels(space.classes, condition_map)
    models = load_models(artifacts, space, meta)
    ruleset = load_ruleset()
    redflag_map = RedFlagMap(space, ruleset.vocabulary, config.resolve(qc.redflag_map))
    resamples = config.evaluation.bootstrap_resamples

    rng = np.random.default_rng([config.seed, 3])
    adults = load_patients(release, "test", None, adults_only=True)
    chosen = np.sort(rng.choice(len(adults), size=min(qc.n_patients, len(adults)), replace=False))
    patients = [adults[i] for i in chosen]
    complete = space.encode_patients(patients)
    labels = space.labels(patients)
    reference = levels[labels]
    say(f"{len(patients):,} sampled test adults (of {len(adults):,})")

    flag_levels, screening_steps, fired = _screen(ruleset, redflag_map.complete_answers(complete))
    say("red-flag screening done")

    nb_model, _ = models["naive_bayes"]
    assert isinstance(nb_model, CalibratedModel) and isinstance(nb_model.model, NaiveBayes)  # noqa: S101
    questions = QuestionSpace(space)
    gain = InformationGain(nb_model.model, questions, mc_samples=qc.mc_samples)
    policies: dict[str, Policy] = {}
    for name in qc.policies:
        if name == "information_gain":
            policies[name] = EIGPolicy(gain)
        elif name == "fixed_order":
            policies[name] = FixedOrderPolicy.from_prior(gain, np.random.default_rng(config.seed))
        else:
            policies[name] = RandomPolicy()

    steps = qc.max_questions
    curves: dict[str, Any] = {}
    final: dict[str, Any] = {}
    examples: dict[str, list[dict[str, Any]]] = {}
    for policy_name, policy in policies.items():
        rows = np.empty((len(patients), steps + 1, space.n_columns), dtype=np.float32)
        asked_counts = np.zeros(len(patients), dtype=np.int64)
        stop_reasons: dict[str, int] = {}
        for i, patient in enumerate(patients):
            trajectory = run(
                questions,
                policy,
                complete[i],
                patient.initial_evidence,
                np.random.default_rng([config.seed, int(chosen[i])]),
                StopRule(max_questions=steps),
            )
            for k in range(steps + 1):
                rows[i, k] = trajectory.rows[min(k, len(trajectory.rows) - 1)]
            asked_counts[i] = len(trajectory.asked)
            stop_reasons[trajectory.stopped_because] = (
                stop_reasons.get(trajectory.stopped_because, 0) + 1
            )
            if i < 3:
                examples.setdefault(policy_name, []).append(
                    {
                        "pathology": patient.pathology,
                        "complaint": release.evidences[patient.initial_evidence].question_en,
                        "asked": [release.evidences[e].question_en for e in trajectory.asked],
                    }
                )
        say(f"{policy_name}: questionnaires done")

        per_model: dict[str, Any] = {}
        for model_name, (model, thresholds) in models.items():
            flat = rows.reshape(-1, space.n_columns)
            probs_all = model.predict_proba(flat).reshape(len(patients), steps + 1, -1)
            curve: dict[str, list[float]] = {
                k: []
                for k in (
                    "top1",
                    "top3",
                    "under_model",
                    "under_combined",
                    "over_model",
                    "over_combined",
                    "emergency_sensitivity_model",
                    "emergency_sensitivity_combined",
                )
            }
            at_steps: dict[str, Any] = {}
            for k in range(steps + 1):
                probs = probs_all[:, k]
                predicted = model_urgency(probs, levels, thresholds)
                combined = combine(predicted, flag_levels)
                t_model, t_comb = _triage(predicted, reference), _triage(combined, reference)
                curve["top1"].append(float(m.top_k_hits(probs, labels, 1).mean()))
                curve["top3"].append(float(m.top_k_hits(probs, labels, 3).mean()))
                curve["under_model"].append(t_model["under"])
                curve["under_combined"].append(t_comb["under"])
                curve["over_model"].append(t_model["over"])
                curve["over_combined"].append(t_comb["over"])
                curve["emergency_sensitivity_model"].append(t_model["emergency_sensitivity"])
                curve["emergency_sensitivity_combined"].append(t_comb["emergency_sensitivity"])
                if k in qc.report_steps:
                    at_steps[str(k)] = {
                        "top1": asdict(
                            m.bootstrap_mean(
                                m.top_k_hits(probs, labels, 1),
                                n_resamples=resamples,
                                seed=config.seed,
                            )
                        ),
                        "top3": asdict(
                            m.bootstrap_mean(
                                m.top_k_hits(probs, labels, 3),
                                n_resamples=resamples,
                                seed=config.seed,
                            )
                        ),
                        "model_only": _with_ci(predicted, reference, resamples, config.seed),
                        "with_red_flags": _with_ci(combined, reference, resamples, config.seed),
                    }
            last = combine(model_urgency(probs_all[:, steps], levels, thresholds), flag_levels)
            missed = {}
            for c in np.unique(labels[reference == Urgency.EMERGENCY]):
                rows_c = labels == c
                missed[space.classes[int(c)]] = {
                    "n": int(rows_c.sum()),
                    "emergency_sensitivity": float((last[rows_c] == Urgency.EMERGENCY).mean()),
                }
            per_model[model_name] = {
                "curve": curve,
                "at_steps": at_steps,
                "emergency_by_condition": missed,
            }
        curves[policy_name] = {name: v["curve"] for name, v in per_model.items()}
        final[policy_name] = {
            "models": {
                name: {
                    "at_steps": v["at_steps"],
                    "emergency_by_condition": v["emergency_by_condition"],
                }
                for name, v in per_model.items()
            },
            "mean_questions": float(asked_counts.mean()),
            "stop_reasons": stop_reasons,
        }
        say(f"{policy_name}: metrics done")

    flags_only = np.where(flag_levels == NO_FLAG, int(Urgency.ROUTINE), flag_levels)
    rule_counts: dict[str, int] = {}
    for ids in fired:
        for rule_id in ids:
            rule_counts[rule_id] = rule_counts.get(rule_id, 0) + 1
    payload = {
        "name": config.name,
        "n_patients": len(patients),
        "n_test_adults": len(adults),
        "max_questions": steps,
        "report_steps": list(qc.report_steps),
        "policies": list(policies),
        "curves": curves,
        "results": final,
        "red_flags": {
            "mapped_findings": list(redflag_map.mapped),
            "unmapped_findings": redflag_map.unmapped,
            "flags_only": _with_ci(flags_only, reference, resamples, config.seed),
            "share_flagged": {
                lvl.name: float((flag_levels == int(lvl)).mean())
                for lvl in (Urgency.URGENT, Urgency.EMERGENCY)
            },
            "screening_steps_mean": float(np.mean(screening_steps)),
            "screening_steps_max": int(np.max(screening_steps)),
            "rule_counts": dict(sorted(rule_counts.items(), key=lambda kv: -kv[1])),
        },
        "reference_counts": np.bincount(reference, minlength=3).tolist(),
        "examples": examples,
        "models": {name: meta["models"][name] for name in models},
        "training_provenance": meta["provenance"],
        "evaluation_provenance": provenance.collect(
            config_sha256=config.sha256,
            data_lock=config.resolve(config.lock_file) if config.lock_file else None,
            synthetic=is_synthetic(data_dir),
        ),
    }
    out = config.resolve(qc.report_dir)
    write_interactive_report(payload, out, labels=MODEL_LABELS)
    say(f"report written to {out}")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Interactive (questionnaire) evaluation")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    out = evaluate_interactive(load_config(args.config))
    print(f"Report written to {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
