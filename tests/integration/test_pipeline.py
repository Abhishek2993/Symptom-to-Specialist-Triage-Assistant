"""End-to-end: synthetic release -> train -> evaluate -> interactive evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from triage.data.ddxplus import DDXPlusRelease
from triage.data.synthetic import SYNTHETIC_REDFLAG_MAP, generate_release, is_synthetic
from triage.evaluation.interactive import evaluate_interactive
from triage.evaluation.run import evaluate
from triage.paths import REPO_ROOT
from triage.pipeline.config import PipelineConfig, load_config
from triage.pipeline.train import METADATA_FILE, train


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory: pytest.TempPathFactory) -> PipelineConfig:
    base = tmp_path_factory.mktemp("pipeline")
    generate_release(base / "ddxplus", n_patients=1200, seed=11)
    config = PipelineConfig.model_validate(
        {
            "name": "integration",
            "seed": 11,
            "data_dir": base / "ddxplus",
            "artifacts_dir": base / "models",
            "report_dir": base / "report",
            "train": {
                "max_patients": 800,
                "validation_patients": 200,
                "augment_copies": 1,
                "gbm": {
                    "num_boost_round": 25,
                    "early_stopping_rounds": 5,
                    "params": {"num_leaves": 7, "min_data_in_leaf": 10},
                },
            },
            "evaluation": {"observation_rates": [1.0, 0.3], "bootstrap_resamples": 20},
            "questionnaire": {
                "n_patients": 60,
                "max_questions": 4,
                "mc_samples": 8,
                "report_steps": [0, 2, 4],
                "report_dir": base / "report_interactive",
                "redflag_map": base / "ddxplus" / SYNTHETIC_REDFLAG_MAP,
            },
        }
    )
    train(config, log=False)
    evaluate(config)
    return config


def test_artifacts_and_report(pipeline: PipelineConfig) -> None:
    artifacts = pipeline.resolve(pipeline.artifacts_dir)
    meta = json.loads((artifacts / METADATA_FILE).read_text())
    assert set(meta["models"]) == {"naive_bayes", "lightgbm"}
    assert meta["provenance"]["synthetic_data"] is True
    report = pipeline.resolve(pipeline.report_dir)
    for name in ("metrics.json", "report.md"):
        assert (report / name).exists()
    text = (report / "report.md").read_text()
    assert text.startswith("> [!WARNING]") and "SYNTHETIC DATA" in text
    metrics = json.loads((report / "metrics.json").read_text())
    assert metrics["n_test"] > 0 and metrics["n_classes"] == 8


def test_feature_mismatch_refused(pipeline: PipelineConfig, tmp_path: Path) -> None:
    other = generate_release(tmp_path / "other", n_patients=50, seed=1)
    # Rewrite the evidences file without one question so the feature layout changes.
    raw = json.loads((other / "release_evidences.json").read_text())
    raw.pop("E_23")
    (other / "release_evidences.json").write_text(json.dumps(raw))
    config = pipeline.model_copy(update={"data_dir": other})
    with pytest.raises((RuntimeError, ValueError, KeyError)):
        evaluate(config)


def test_synthetic_release_is_valid(tmp_path: Path) -> None:
    root = generate_release(tmp_path / "syn", n_patients=100, seed=3)
    release = DDXPlusRelease.from_dir(root)
    assert is_synthetic(root)
    assert release.validate_definitions() == []
    for patient in release.patients("test"):
        assert release.validate_patient(patient) == []


@pytest.mark.parametrize("name", ["phase2.yaml", "smoke.yaml"])
def test_shipped_configs_validate(name: str) -> None:
    config = load_config(REPO_ROOT / "configs" / name)
    assert config.questionnaire.max_questions >= max(config.questionnaire.report_steps)


@pytest.mark.parametrize(
    "change",
    [
        {"train": {"keep_prob": [0.5, 0.2]}},
        {"evaluation": {"observation_rates": [0.0]}},
        {"questionnaire": {"max_questions": 3, "report_steps": [0, 4]}},
        {"questionnaire": {"policies": []}},
        {"name": "Has Spaces"},
        {"unknown_key": 1},
    ],
)
def test_config_rejects_bad_values(pipeline: PipelineConfig, change: dict[str, object]) -> None:
    raw = json.loads(pipeline.model_dump_json()) | change
    with pytest.raises(ValidationError):
        PipelineConfig.model_validate(raw)


def test_interactive_evaluation(pipeline: PipelineConfig) -> None:
    out = evaluate_interactive(pipeline, log=False)
    payload = json.loads((out / "metrics.json").read_text())
    assert payload["n_patients"] == 60
    assert (out / "report.md").read_text().startswith("> [!WARNING]")
    for name in ("accuracy_vs_questions.png", "triage_vs_questions.png"):
        assert (out / name).stat().st_size > 1000
    for policy, by_model in payload["curves"].items():
        for model, curve in by_model.items():
            assert len(curve["top1"]) == 5, (policy, model)
            # Red flags can only escalate: never more under-triage, never less over-triage.
            under_m, under_c = np.array(curve["under_model"]), np.array(curve["under_combined"])
            over_m, over_c = np.array(curve["over_model"]), np.array(curve["over_combined"])
            assert (under_c <= under_m + 1e-12).all()
            assert (over_c >= over_m - 1e-12).all()
    assert payload["red_flags"]["mapped_findings"]
    assert payload["results"]["information_gain"]["mean_questions"] <= 4
