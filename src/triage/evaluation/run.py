"""Evaluate trained models on the DDXPlus test split and write the report.

The test split is touched only here. For each observation rate r, every test patient's record
is masked once (same mask for every model, seeded): each question is answered with probability
r, the initial complaint is always known. r = 1.0 is the standard, fully observed DDXPlus
setting; lower rates approximate a short questionnaire. The interactive evaluation, with
questions chosen adaptively, is Phase 3.

Usage::

    python -m triage.evaluation.run --config configs/phase2.yaml
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from triage.data.ddxplus import DDXPlusRelease
from triage.data.synthetic import is_synthetic
from triage.evaluation import metrics as m
from triage.evaluation.report import write_report
from triage.features.encoding import FeatureSpace
from triage.knowledge.conditions import load_condition_map
from triage.models.base import DifferentialModel, FloatArray
from triage.models.calibration import CalibratedModel
from triage.models.gbm import GradientBoostedModel
from triage.models.naive_bayes import NaiveBayes
from triage.pipeline import provenance
from triage.pipeline.config import PipelineConfig, load_config
from triage.pipeline.train import METADATA_FILE, load_patients
from triage.specialist import recommend_specialists, specialist_match
from triage.urgency.policy import (
    RiskThresholds,
    class_levels,
    model_urgency,
    reference_from_severity,
    risk_scores,
)

MODEL_LABELS = {"naive_bayes": "Naive Bayes", "lightgbm": "LightGBM"}


def load_models(
    artifacts: Path, space: FeatureSpace, meta: dict[str, Any]
) -> dict[str, tuple[CalibratedModel, RiskThresholds]]:
    loaded: dict[str, tuple[CalibratedModel, RiskThresholds]] = {}
    for name, info in meta["models"].items():
        path = artifacts / info["file"]
        base: DifferentialModel = (
            NaiveBayes.load(path, space)
            if name == "naive_bayes"
            else GradientBoostedModel.load(path, space)
        )
        loaded[name] = (
            CalibratedModel(base, float(info["temperature"])),
            RiskThresholds(**info["thresholds"]),
        )
    return loaded


def _triage_block(
    predicted: np.ndarray, reference: np.ndarray, resamples: int, seed: int
) -> dict[str, Any]:
    ind = m.triage_indicators(predicted, reference)

    def est(values: np.ndarray) -> dict[str, float | int]:
        return asdict(m.bootstrap_mean(values, n_resamples=resamples, seed=seed))

    return {
        "under_triage": est(ind.under),
        "dangerous_under_triage": est(ind.dangerous_under),
        "emergency_sensitivity": est(ind.emergency_hit),
        "over_triage": est(ind.over),
        "exact": est(ind.exact),
        "confusion": m.urgency_confusion(predicted, reference).tolist(),
    }


def tradeoff_curve(
    probs: FloatArray, levels: np.ndarray, reference: np.ndarray, urgent_threshold: float
) -> dict[str, list[float]]:
    """Emergency sensitivity and over-triage as the emergency threshold varies (descriptive)."""
    grid = np.unique(np.concatenate([np.geomspace(1e-4, 1.0, 60), [urgent_threshold]]))
    sens, over = [], []
    for tau in grid:
        predicted = model_urgency(probs, levels, RiskThresholds(float(tau), urgent_threshold))
        ind = m.triage_indicators(predicted, reference)
        sens.append(float(ind.emergency_hit.mean()) if len(ind.emergency_hit) else float("nan"))
        over.append(float(ind.over.mean()))
    return {"threshold": grid.tolist(), "emergency_sensitivity": sens, "over_triage": over}


def evaluate(config: PipelineConfig) -> Path:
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
    ec = config.evaluation
    resamples = ec.bootstrap_resamples

    patients = load_patients(
        release, "test", ec.max_patients, adults_only=ec.population == "adults"
    )
    complete = space.encode_patients(patients)
    labels = space.labels(patients)
    initial = space.initial_known(patients)
    severity = np.array([release.conditions[c].severity for c in space.classes])[labels]
    references = {
        "reference_urgency": levels[labels],  # primary: knowledge/conditions.yaml
        "ddxplus_severity": reference_from_severity(severity),  # sensitivity analysis
    }
    reference_specialists = [
        condition_map.by_name()[space.classes[i]].primary_specialist for i in labels
    ]

    results: dict[str, dict[str, Any]] = {name: {} for name in models}
    curves: dict[str, dict[str, list[float]]] = {}
    reliability: dict[str, dict[str, list[float]]] = {}
    curve_rate = sorted(ec.observation_rates)[len(ec.observation_rates) // 2]
    for rate in ec.observation_rates:
        if rate >= 1.0:
            features = complete
        else:
            rng = np.random.default_rng([config.seed, round(rate * 1000)])
            known = space.sample_known(complete, np.full(len(patients), rate), rng, initial)
            features = space.apply_known(complete, known)
        for name, (model, thresholds) in models.items():
            probs = model.predict_proba(features)
            predicted = model_urgency(probs, levels, thresholds)
            specialists = recommend_specialists(
                probs,
                predicted,
                space.classes,
                condition_map,
                min_confidence=config.specialist_min_confidence,
            )
            block: dict[str, Any] = {"n": len(labels)}
            for k in (1, 3, 5):
                block[f"top{k}"] = asdict(
                    m.bootstrap_mean(
                        m.top_k_hits(probs, labels, k), n_resamples=resamples, seed=config.seed
                    )
                )
            block["nll"] = asdict(
                m.bootstrap_mean(
                    m.nll_terms(probs, labels), n_resamples=resamples, seed=config.seed
                )
            )

            def ece(idx: np.ndarray, p: FloatArray = probs) -> float:
                return m.expected_calibration_error(p[idx], labels[idx])

            block["ece"] = asdict(
                m.bootstrap_statistic(
                    ece,
                    len(labels),
                    n_resamples=min(resamples, 200),
                    seed=config.seed,
                )
            )
            for ref_name, reference in references.items():
                block[ref_name] = _triage_block(predicted, reference, resamples, config.seed)
            block["specialist_match"] = asdict(
                m.bootstrap_mean(
                    specialist_match(specialists, reference_specialists),
                    n_resamples=resamples,
                    seed=config.seed,
                )
            )
            p_e, _ = risk_scores(probs, levels)
            block["mean_p_emergency"] = float(p_e.mean())
            results[name][f"{rate:g}"] = block
            if rate == curve_rate:
                curves[name] = tradeoff_curve(
                    probs, levels, references["reference_urgency"], thresholds.urgent
                )
                curves[name]["chosen_threshold"] = [thresholds.emergency]
                conf, acc, count = m.reliability_curve(probs, labels)
                reliability[name] = {
                    "confidence": conf.tolist(),
                    "accuracy": acc.tolist(),
                    "count": count.tolist(),
                }

    agreement = np.zeros((3, 3), dtype=int)
    for c in space.classes:
        a = int(condition_map.by_name()[c].urgency)
        b = int(reference_from_severity(np.array([release.conditions[c].severity]))[0])
        agreement[a, b] += 1

    out = config.resolve(config.report_dir)
    payload = {
        "name": config.name,
        "population": ec.population,
        "n_test": len(labels),
        "n_classes": len(space.classes),
        "observation_rates": list(ec.observation_rates),
        "curve_rate": curve_rate,
        "models": {name: meta["models"][name] for name in models},
        "results": results,
        "tradeoff_curves": curves,
        "reliability": reliability,
        "reference_agreement": agreement.tolist(),
        "reference_counts": {
            ref: np.bincount(values, minlength=3).tolist() for ref, values in references.items()
        },
        "training_provenance": meta["provenance"],
        "evaluation_provenance": provenance.collect(
            config_sha256=config.sha256,
            data_lock=config.resolve(config.lock_file) if config.lock_file else None,
            synthetic=is_synthetic(data_dir),
        ),
    }
    write_report(payload, out, labels=MODEL_LABELS)
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate trained models; write the report")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    out = evaluate(load_config(args.config))
    print(f"Report written to {out / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
