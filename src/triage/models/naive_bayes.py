"""Categorical naive Bayes over the tri-state feature space.

Why keep such a simple model:

* "Not asked" is handled *exactly*: an unknown feature is marginalised out, which for naive
  Bayes means skipping its term. No masking augmentation is needed.
* It is a full generative model P(answer | condition), which is what the adaptive
  questionnaire (Phase 3) needs to compute the expected information gain of a question.
* It is a transparent baseline that the gradient-boosted model has to beat.

Its known weakness, the independence assumption, makes it overconfident. Temperature scaling
(:mod:`triage.models.calibration`) corrects the calibration but not the ranking.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from triage.features.encoding import FeatureSpace
from triage.models.base import FloatArray, log_softmax

AGE_EDGES = np.array([5.0, 18.0, 40.0, 65.0], dtype=np.float32)  # bands for the age column


class NaiveBayes:
    def __init__(self, space: FeatureSpace, alpha: float = 1.0) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.space = space
        self.classes = space.classes
        self.alpha = alpha
        # Per column: the encoded values that index its likelihood table.
        self._levels: list[npt.NDArray[np.float32]] = []
        for column in space.columns:
            if column.kind == "age":
                levels = np.arange(len(AGE_EDGES) + 1, dtype=np.float32)
            elif column.kind in ("sex", "binary", "multi"):
                levels = np.array([0.0, 1.0], dtype=np.float32)
            elif column.kind == "ordinal":
                levels = np.array(sorted(float(v) for v in column.categories), dtype=np.float32)
            else:
                levels = np.arange(len(column.categories), dtype=np.float32)
            self._levels.append(levels)
        self.log_prior: FloatArray = np.zeros(len(self.classes))
        self.log_likelihood: list[FloatArray] = []

    def _value_index(self, col: int, values: npt.NDArray[np.float32]) -> npt.NDArray[np.int64]:
        if self.space.columns[col].kind == "age":
            return np.searchsorted(AGE_EDGES, values, side="right").astype(np.int64)
        levels = self._levels[col]
        index = np.searchsorted(levels, values).astype(np.int64)
        index = np.clip(index, 0, len(levels) - 1)
        if not np.array_equal(levels[index], values):
            bad = values[levels[index] != values][:3]
            raise ValueError(f"column {self.space.columns[col].name}: unexpected values {bad}")
        return index

    def fit(self, features: npt.NDArray[np.float32], labels: npt.NDArray[np.int64]) -> NaiveBayes:
        n_classes = len(self.classes)
        class_counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
        self.log_prior = np.log(
            (class_counts + self.alpha) / (class_counts.sum() + self.alpha * n_classes)
        )
        self.log_likelihood = []
        for col in range(self.space.n_columns):
            values = features[:, col]
            known = ~np.isnan(values)
            n_levels = len(self._levels[col])
            counts = np.zeros((n_classes, n_levels))
            np.add.at(counts, (labels[known], self._value_index(col, values[known])), 1.0)
            totals = counts.sum(axis=1, keepdims=True)
            self.log_likelihood.append(
                np.log((counts + self.alpha) / (totals + self.alpha * n_levels))
            )
        return self

    def predict_log_proba(self, features: npt.NDArray[np.float32]) -> FloatArray:
        if not self.log_likelihood:
            raise RuntimeError("model is not fitted")
        scores = np.tile(self.log_prior, (features.shape[0], 1))
        for col in range(self.space.n_columns):
            values = features[:, col]
            known = ~np.isnan(values)
            if known.any():
                index = self._value_index(col, values[known])
                scores[known] += self.log_likelihood[col][:, index].T
        return log_softmax(scores)

    # ------------------------------------------------------------------ persistence

    def save(self, path: Path) -> None:
        arrays = {f"ll_{i}": table for i, table in enumerate(self.log_likelihood)}
        payload: dict[str, Any] = {
            "log_prior": self.log_prior,
            "alpha": np.array(self.alpha),
            **arrays,
        }
        np.savez_compressed(path, **payload)

    @classmethod
    def load(cls, path: Path, space: FeatureSpace) -> NaiveBayes:
        with np.load(path) as data:
            model = cls(space, alpha=float(data["alpha"]))
            model.log_prior = data["log_prior"]
            model.log_likelihood = [data[f"ll_{i}"] for i in range(space.n_columns)]
        return model
