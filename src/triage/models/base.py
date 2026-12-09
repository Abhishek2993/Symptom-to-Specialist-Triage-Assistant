"""Common interface and numerical helpers for differential models."""

from __future__ import annotations

from typing import Protocol

import numpy as np
import numpy.typing as npt

FloatArray = npt.NDArray[np.float64]


class DifferentialModel(Protocol):
    """Maps encoded rows (NaN = not asked) to log-probabilities over ``classes``."""

    classes: tuple[str, ...]

    def predict_log_proba(self, features: npt.NDArray[np.float32]) -> FloatArray: ...


def log_softmax(logits: FloatArray) -> FloatArray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    result: FloatArray = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    return result


def softmax(logits: FloatArray) -> FloatArray:
    result: FloatArray = np.exp(log_softmax(logits))
    return result
