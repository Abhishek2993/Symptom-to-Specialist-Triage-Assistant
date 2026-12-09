"""Temperature scaling (Guo et al., 2017).

A single parameter T rescales log-probabilities: ``p = softmax(log p_model / T)``. T > 1
softens an overconfident model. Because it preserves the ranking, top-k accuracy is unchanged;
only the probabilities, which drive the risk-weighted urgency policy, are corrected. T is fitted
on the validation split only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from triage.models.base import DifferentialModel, FloatArray, log_softmax

_GOLDEN = (np.sqrt(5.0) - 1.0) / 2.0


def negative_log_likelihood(log_probs: FloatArray, labels: npt.NDArray[np.int64]) -> float:
    return float(-log_probs[np.arange(len(labels)), labels].mean())


def fit_temperature(
    log_probs: FloatArray,
    labels: npt.NDArray[np.int64],
    *,
    bounds: tuple[float, float] = (0.05, 20.0),
    tolerance: float = 1e-4,
) -> float:
    """Golden-section search for the NLL-minimising temperature (NLL is unimodal in log T)."""
    low, high = np.log(bounds[0]), np.log(bounds[1])

    def loss(log_t: float) -> float:
        return negative_log_likelihood(log_softmax(log_probs / np.exp(log_t)), labels)

    a, b = low, high
    c, d = b - _GOLDEN * (b - a), a + _GOLDEN * (b - a)
    fc, fd = loss(c), loss(d)
    while b - a > tolerance:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - _GOLDEN * (b - a)
            fc = loss(c)
        else:
            a, c, fc = c, d, fd
            d = a + _GOLDEN * (b - a)
            fd = loss(d)
    return float(np.exp((a + b) / 2.0))


@dataclass
class CalibratedModel:
    """Wraps any differential model with a fitted temperature."""

    model: DifferentialModel
    temperature: float

    @property
    def classes(self) -> tuple[str, ...]:
        return self.model.classes

    def predict_log_proba(self, features: npt.NDArray[np.float32]) -> FloatArray:
        return log_softmax(self.model.predict_log_proba(features) / self.temperature)

    def predict_proba(self, features: npt.NDArray[np.float32]) -> FloatArray:
        result: FloatArray = np.exp(self.predict_log_proba(features))
        return result
