"""Train the Phase 2 baselines: naive Bayes and LightGBM, calibrated, with urgency thresholds.

Splits are used strictly:

* train: model fitting (NB on complete records; LightGBM on masked copies);
* validate: early stopping, temperature fitting, urgency-threshold tuning;
* test: never touched here (only by ``triage.evaluation.run``).

Usage::

    python -m triage.pipeline.train --config configs/phase2.yaml
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt

from triage.data.ddxplus import DDXPlusRelease, Patient, Split
from triage.data.synthetic import is_synthetic
from triage.features.encoding import FeatureSpace
from triage.knowledge.conditions import load_condition_map
from triage.models.calibration import CalibratedModel, fit_temperature
from triage.models.gbm import GradientBoostedModel
from triage.models.naive_bayes import NaiveBayes
from triage.pipeline import provenance
from triage.pipeline.config import PipelineConfig, load_config
from triage.population import ADULT_MIN_AGE
from triage.urgency.policy import class_levels, tune_thresholds

MODEL_FILES = {"naive_bayes": "naive_bayes.npz", "lightgbm": "lightgbm.txt"}
METADATA_FILE = "metadata.json"


def load_patients(
    release: DDXPlusRelease, split: Split, limit: int | None, *, adults_only: bool
) -> list[Patient]:
    patients: list[Patient] = []
    for patient in release.patients(split):
        if adults_only and patient.age < ADULT_MIN_AGE:
            continue
        patients.append(patient)
        if limit is not None and len(patients) >= limit:
            break
    return patients


@dataclass
class MaskedSample:
    features: npt.NDArray[np.float32]
    labels: npt.NDArray[np.int64]


def masked_sample(
    space: FeatureSpace,
    patients: Sequence[Patient],
    rng: np.random.Generator,
    keep_prob: tuple[float, float],
    copies: int,
    include_complete: bool,
) -> MaskedSample:
    """Complete records plus ``copies`` masked versions with per-row keep probabilities."""
    complete = space.encode_patients(patients)
    labels = space.labels(patients)
    initial = space.initial_known(patients)
    blocks = [complete] if include_complete else []
    for _ in range(copies):
        rates = rng.uniform(keep_prob[0], keep_prob[1], size=len(patients))
        known = space.sample_known(complete, rates, rng, initial)
        blocks.append(space.apply_known(complete, known))
    n_blocks = len(blocks)
    return MaskedSample(np.vstack(blocks), np.tile(labels, n_blocks))


def train(config: PipelineConfig, *, log: bool = True) -> Path:
    started = time.perf_counter()

    def say(message: str) -> None:
        if log:
            print(f"[{time.perf_counter() - started:7.1f}s] {message}", flush=True)

    rng = np.random.default_rng(config.seed)
    data_dir = config.resolve(config.data_dir)
    out = config.resolve(config.artifacts_dir)
    out.mkdir(parents=True, exist_ok=True)
    release = DDXPlusRelease.from_dir(data_dir)
    space = FeatureSpace(release)
    condition_map = load_condition_map()
    levels = class_levels(space.classes, condition_map)
    adults_only = config.evaluation.population == "adults"
    say(f"{space.n_columns} feature columns, {len(space.classes)} classes")

    train_patients = load_patients(release, "train", config.train.max_patients, adults_only=False)
    valid_patients = load_patients(
        release, "validate", config.train.validation_patients, adults_only=adults_only
    )
    say(f"loaded {len(train_patients):,} train / {len(valid_patients):,} validation patients")

    # Naive Bayes: complete records (unknowns are marginalised out at prediction time).
    nb = NaiveBayes(space, alpha=config.train.nb_alpha).fit(
        space.encode_patients(train_patients), space.labels(train_patients)
    )
    say("naive Bayes fitted")

    tc = config.train
    train_sample = masked_sample(
        space, train_patients, rng, tc.keep_prob, tc.augment_copies, tc.include_complete_copy
    )
    valid_sample = masked_sample(space, valid_patients, rng, tc.keep_prob, 1, False)
    del train_patients
    say(f"LightGBM training matrix {train_sample.features.shape}")
    gbm = GradientBoostedModel(space).fit(
        train_sample.features,
        train_sample.labels,
        valid_sample.features,
        valid_sample.labels,
        params=tc.gbm.params,
        num_boost_round=tc.gbm.num_boost_round,
        early_stopping_rounds=tc.gbm.early_stopping_rounds,
        seed=config.seed,
    )
    del train_sample
    assert gbm.booster is not None  # noqa: S101
    say(f"LightGBM fitted ({gbm.booster.best_iteration} rounds)")

    reference = levels[valid_sample.labels]
    models_meta: dict[str, object] = {}
    for name, model in (("naive_bayes", nb), ("lightgbm", gbm)):
        temperature = fit_temperature(
            model.predict_log_proba(valid_sample.features), valid_sample.labels
        )
        probs = CalibratedModel(model, temperature).predict_proba(valid_sample.features)
        thresholds = tune_thresholds(
            probs,
            reference,
            levels,
            emergency_sensitivity=config.urgency.emergency_sensitivity,
            urgent_sensitivity=config.urgency.urgent_sensitivity,
        )
        models_meta[name] = {
            "file": MODEL_FILES[name],
            "temperature": temperature,
            "thresholds": thresholds.to_dict(),
        }
        say(f"{name}: T={temperature:.3f}, thresholds={thresholds.to_dict()}")
    nb.save(out / MODEL_FILES["naive_bayes"])
    gbm.save(out / MODEL_FILES["lightgbm"])

    metadata = {
        "config": json.loads(config.model_dump_json()),
        "feature_fingerprint": space.fingerprint(),
        "classes": list(space.classes),
        "models": models_meta,
        "validation_rows": len(valid_sample.labels),
        "provenance": provenance.collect(
            config_sha256=config.sha256,
            data_lock=config.resolve(config.lock_file) if config.lock_file else None,
            synthetic=is_synthetic(data_dir),
        ),
    }
    (out / METADATA_FILE).write_text(json.dumps(metadata, indent=2) + "\n")
    say(f"artifacts written to {out}")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the Phase 2 baseline models")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args(argv)
    train(load_config(args.config))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
