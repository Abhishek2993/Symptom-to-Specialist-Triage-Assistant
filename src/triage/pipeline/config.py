"""Typed pipeline configuration (``configs/*.yaml``)."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from triage.paths import REPO_ROOT


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class GBMConfig(_Strict):
    num_boost_round: int = Field(default=1000, ge=1)
    early_stopping_rounds: int = Field(default=30, ge=1)
    params: dict[str, Any] = Field(default_factory=dict)


class TrainConfig(_Strict):
    max_patients: int | None = Field(default=250_000, ge=1)
    validation_patients: int | None = Field(default=50_000, ge=1)
    augment_copies: int = Field(default=2, ge=1)
    include_complete_copy: bool = True
    keep_prob: tuple[float, float] = (0.05, 1.0)
    nb_alpha: float = Field(default=1.0, gt=0)
    gbm: GBMConfig = GBMConfig()

    @model_validator(mode="after")
    def _keep_prob_range(self) -> Self:
        low, high = self.keep_prob
        if not 0.0 < low <= high <= 1.0:
            raise ValueError("keep_prob must satisfy 0 < low <= high <= 1")
        return self


class UrgencyConfig(_Strict):
    emergency_sensitivity: float = Field(default=0.99, gt=0, le=1)
    urgent_sensitivity: float = Field(default=0.95, gt=0, le=1)


class EvaluationConfig(_Strict):
    population: Literal["adults", "all"] = "adults"
    max_patients: int | None = Field(default=None, ge=1)
    observation_rates: tuple[float, ...] = (1.0, 0.5, 0.25, 0.1)
    bootstrap_resamples: int = Field(default=1000, ge=10)

    @model_validator(mode="after")
    def _rates(self) -> Self:
        if not all(0.0 < r <= 1.0 for r in self.observation_rates):
            raise ValueError("observation rates must be in (0, 1]")
        return self


class QuestionnaireConfig(_Strict):
    n_patients: int = Field(default=3000, ge=1)  # random sample of test adults
    max_questions: int = Field(default=12, ge=1)
    mc_samples: int = Field(default=32, ge=4)  # Monte Carlo draws for multi-choice EIG
    policies: tuple[Literal["information_gain", "fixed_order", "random"], ...] = (
        "information_gain",
        "fixed_order",
        "random",
    )
    report_steps: tuple[int, ...] = (0, 4, 8, 12)  # steps reported with confidence intervals
    report_dir: Path = Path("eval/reports/phase3")
    redflag_map: Path = Path("knowledge/ddxplus_redflag_map.yaml")

    @model_validator(mode="after")
    def _steps(self) -> Self:
        if any(not 0 <= k <= self.max_questions for k in self.report_steps):
            raise ValueError("report_steps must lie between 0 and max_questions")
        if not self.policies:
            raise ValueError("at least one policy is required")
        return self


class PipelineConfig(_Strict):
    name: str = Field(pattern=r"^[a-z0-9_-]+$")
    seed: int
    data_dir: Path
    lock_file: Path | None = None
    artifacts_dir: Path
    report_dir: Path
    train: TrainConfig = TrainConfig()
    urgency: UrgencyConfig = UrgencyConfig()
    specialist_min_confidence: float = Field(default=0.5, gt=0, le=1)
    evaluation: EvaluationConfig = EvaluationConfig()
    questionnaire: QuestionnaireConfig = QuestionnaireConfig()

    def resolve(self, path: Path) -> Path:
        return path if path.is_absolute() else REPO_ROOT / path

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


def load_config(path: Path) -> PipelineConfig:
    with path.open(encoding="utf-8") as handle:
        return PipelineConfig.model_validate(yaml.safe_load(handle))
