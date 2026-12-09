"""Evaluation metrics, each defined per patient so that it can be bootstrapped.

Definitions (also in docs/EVALUATION.md):

* top-k accuracy: the true pathology is among the k most probable.
* NLL: mean negative log-probability of the true pathology.
* ECE: expected calibration error of the top-1 confidence, equal-width bins.
* under-triage: predicted urgency *lower* than the reference (any level). The headline safety
  metric. Dangerous under-triage: reference EMERGENCY predicted ROUTINE.
* over-triage: predicted urgency higher than the reference.
* emergency sensitivity: share of reference-EMERGENCY cases predicted EMERGENCY.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from triage.domain import Urgency
from triage.models.base import FloatArray

BoolArray = npt.NDArray[np.bool_]
IntArray = npt.NDArray[np.int64]


def top_k_hits(probs: FloatArray, labels: IntArray, k: int) -> BoolArray:
    k = min(k, probs.shape[1])
    top = np.argpartition(-probs, kth=k - 1, axis=1)[:, :k]
    hits: BoolArray = (top == labels[:, None]).any(axis=1)
    return hits


def nll_terms(probs: FloatArray, labels: IntArray) -> FloatArray:
    result: FloatArray = -np.log(np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0))
    return result


def expected_calibration_error(probs: FloatArray, labels: IntArray, n_bins: int = 15) -> float:
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    bins = np.minimum((confidence * n_bins).astype(np.int64), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        in_bin = bins == b
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)


def reliability_curve(
    probs: FloatArray, labels: IntArray, n_bins: int = 10
) -> tuple[FloatArray, FloatArray, IntArray]:
    """(mean confidence, accuracy, count) per non-empty bin."""
    confidence = probs.max(axis=1)
    correct = probs.argmax(axis=1) == labels
    bins = np.minimum((confidence * n_bins).astype(np.int64), n_bins - 1)
    conf, acc, count = [], [], []
    for b in range(n_bins):
        in_bin = bins == b
        if in_bin.any():
            conf.append(confidence[in_bin].mean())
            acc.append(correct[in_bin].mean())
            count.append(int(in_bin.sum()))
    return np.array(conf), np.array(acc), np.array(count, dtype=np.int64)


def urgency_confusion(predicted: IntArray, reference: IntArray) -> IntArray:
    """3x3 counts, rows = reference (ROUTINE, URGENT, EMERGENCY), columns = predicted."""
    matrix = np.zeros((3, 3), dtype=np.int64)
    np.add.at(matrix, (reference, predicted), 1)
    return matrix


@dataclass(frozen=True)
class TriageIndicators:
    """Per-patient 0/1 indicators (``emergency_hit`` covers reference-EMERGENCY rows only)."""

    under: BoolArray
    over: BoolArray
    exact: BoolArray
    dangerous_under: BoolArray  # reference EMERGENCY predicted ROUTINE; denominator: all rows
    emergency_hit: BoolArray  # restricted to reference-EMERGENCY rows


def triage_indicators(predicted: IntArray, reference: IntArray) -> TriageIndicators:
    is_emergency = reference == Urgency.EMERGENCY
    return TriageIndicators(
        under=predicted < reference,
        over=predicted > reference,
        exact=predicted == reference,
        dangerous_under=is_emergency & (predicted == Urgency.ROUTINE),
        emergency_hit=(predicted[is_emergency] == Urgency.EMERGENCY),
    )


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float
    n: int

    def format(self, percent: bool = True, digits: int = 1) -> str:
        if self.n == 0:
            return "n/a"
        if percent:
            value, low, high = (f"{100 * x:.{digits}f}" for x in (self.value, self.low, self.high))
            return f"{value}% [{low}, {high}]"
        return f"{self.value:.3f} [{self.low:.3f}, {self.high:.3f}]"


def bootstrap_mean(
    values: npt.NDArray[np.bool_] | FloatArray,
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> Estimate:
    """Mean with a percentile bootstrap confidence interval."""
    data = np.asarray(values, dtype=np.float64)
    n = len(data)
    if n == 0:
        return Estimate(float("nan"), float("nan"), float("nan"), 0)
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples)
    for i in range(n_resamples):
        means[i] = data[rng.integers(0, n, n)].mean()
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(means, [alpha, 1.0 - alpha])
    return Estimate(float(data.mean()), float(low), float(high), n)


def bootstrap_statistic(
    statistic: Callable[[IntArray], float],
    n: int,
    *,
    n_resamples: int = 200,
    confidence: float = 0.95,
    seed: int = 0,
) -> Estimate:
    """Bootstrap for statistics that are not per-row means (e.g. ECE). ``statistic`` takes
    row indices."""
    rng = np.random.default_rng(seed)
    point = statistic(np.arange(n, dtype=np.int64))
    samples = np.array([statistic(rng.integers(0, n, n)) for _ in range(n_resamples)])
    alpha = (1.0 - confidence) / 2.0
    low, high = np.quantile(samples, [alpha, 1.0 - alpha])
    return Estimate(point, float(low), float(high), n)
