"""Risk-weighted urgency from the differential, combined with red flags (ADR 0003, ADR 0005).

For each patient the model gives a probability per condition, and each condition has a
reference urgency (``knowledge/conditions.yaml``). Then

* P(emergency) = sum of probabilities of EMERGENCY-level conditions;
* P(urgent or worse) = sum over URGENT- and EMERGENCY-level conditions;
* model urgency = EMERGENCY if P(emergency) >= tau_E, else URGENT if P(urgent or worse) >= tau_U,
  else ROUTINE;
* final urgency = max(model urgency, red-flag urgency). Nothing can lower it.

The thresholds are a *safety* choice: they are tuned on the validation split to reach a target
sensitivity (e.g. 99% of EMERGENCY cases flagged EMERGENCY), and the price is reported as the
over-triage rate. A low threshold such as 0.05 means "escalate if there is a 1-in-20 chance of an
emergency condition".
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
import numpy.typing as npt

from triage.domain import Urgency
from triage.knowledge.conditions import ConditionMap
from triage.models.base import FloatArray

IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class RiskThresholds:
    emergency: float
    urgent: float

    def __post_init__(self) -> None:
        for value in (self.emergency, self.urgent):
            if not 0.0 < value <= 1.0:
                raise ValueError(f"thresholds must be in (0, 1], got {value}")

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def class_levels(classes: Sequence[str], condition_map: ConditionMap) -> IntArray:
    """Reference urgency (as int) of each model class, in class order."""
    by_name = condition_map.by_name()
    missing = [c for c in classes if c not in by_name]
    if missing:
        raise KeyError(f"conditions missing from the condition map: {missing}")
    return np.array([int(by_name[c].urgency) for c in classes], dtype=np.int64)


def risk_scores(probs: FloatArray, levels: IntArray) -> tuple[FloatArray, FloatArray]:
    """(P(emergency), P(urgent or worse)) per row."""
    p_emergency = probs[:, levels == Urgency.EMERGENCY].sum(axis=1)
    p_urgent_plus = probs[:, levels >= Urgency.URGENT].sum(axis=1)
    return p_emergency, p_urgent_plus


def model_urgency(probs: FloatArray, levels: IntArray, thresholds: RiskThresholds) -> IntArray:
    p_emergency, p_urgent_plus = risk_scores(probs, levels)
    out = np.full(len(probs), int(Urgency.ROUTINE), dtype=np.int64)
    out[p_urgent_plus >= thresholds.urgent] = int(Urgency.URGENT)
    out[p_emergency >= thresholds.emergency] = int(Urgency.EMERGENCY)
    return out


def combine(model_levels: IntArray, red_flag_levels: IntArray | None) -> IntArray:
    """Final urgency: the most urgent of the sources (red flags: -1 = none fired)."""
    if red_flag_levels is None:
        return model_levels
    return np.maximum(model_levels, red_flag_levels)


def _threshold_for_sensitivity(scores: FloatArray, target: float) -> float:
    """Largest threshold t such that the share of ``scores >= t`` is at least ``target``."""
    if len(scores) == 0:
        raise ValueError("no positive cases to tune on")
    ordered = np.sort(scores)[::-1]
    k = int(np.ceil(target * len(ordered)))  # need at least k positives flagged
    k = min(max(k, 1), len(ordered))
    return float(max(ordered[k - 1], 1e-9))


def tune_thresholds(
    probs: FloatArray,
    reference: IntArray,
    levels: IntArray,
    *,
    emergency_sensitivity: float,
    urgent_sensitivity: float,
) -> RiskThresholds:
    """Choose thresholds on validation data to meet sensitivity targets.

    * emergency: among reference-EMERGENCY cases, the share predicted EMERGENCY.
    * urgent: among reference URGENT-or-worse cases, the share predicted URGENT or worse.
    """
    p_emergency, p_urgent_plus = risk_scores(probs, levels)
    tau_e = _threshold_for_sensitivity(
        p_emergency[reference == Urgency.EMERGENCY], emergency_sensitivity
    )
    tau_u = _threshold_for_sensitivity(
        p_urgent_plus[reference >= Urgency.URGENT], urgent_sensitivity
    )
    return RiskThresholds(emergency=min(tau_e, 1.0), urgent=min(tau_u, 1.0))


def reference_from_severity(severity: IntArray) -> IntArray:
    """Second reference standard from DDXPlus severity (1 = most severe), for sensitivity
    analysis only: 1-2 → EMERGENCY, 3 → URGENT, 4-5 → ROUTINE (docs/EVALUATION.md)."""
    out = np.full(len(severity), int(Urgency.ROUTINE), dtype=np.int64)
    out[severity == 3] = int(Urgency.URGENT)
    out[severity <= 2] = int(Urgency.EMERGENCY)
    return out
