"""Deterministic specialist recommendation (ADR 0003).

1. EMERGENCY → emergency medicine, whatever the differential says.
2. If the leading condition is not clearly ahead (probability below ``min_confidence``) →
   general physician: when the model is unsure, a generalist is the safe first contact.
3. Otherwise → the leading condition's ``primary_specialist`` from the reviewed condition map.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from triage.domain import Specialist, Urgency
from triage.knowledge.conditions import ConditionMap
from triage.models.base import FloatArray

DEFAULT_MIN_CONFIDENCE = 0.5


def recommend_specialists(
    probs: FloatArray,
    urgency: npt.NDArray[np.int64],
    classes: Sequence[str],
    condition_map: ConditionMap,
    *,
    min_confidence: float = DEFAULT_MIN_CONFIDENCE,
) -> list[Specialist]:
    by_name = condition_map.by_name()
    primary = [by_name[c].primary_specialist for c in classes]
    top = probs.argmax(axis=1)
    out: list[Specialist] = []
    for row, level in enumerate(urgency):
        if level == Urgency.EMERGENCY:
            out.append(Specialist.EMERGENCY_MEDICINE)
        elif probs[row, top[row]] < min_confidence:
            out.append(Specialist.GENERAL_PHYSICIAN)
        else:
            out.append(primary[top[row]])
    return out


def reference_specialist(pathology: str, condition_map: ConditionMap) -> Specialist:
    return condition_map.by_name()[pathology].primary_specialist


def specialist_match(
    recommended: Sequence[Specialist], reference: Sequence[Specialist]
) -> npt.NDArray[np.bool_]:
    """Exact match against the true condition's primary specialist.

    Strict on purpose: a general-physician fallback, or emergency medicine because of
    over-triage, counts as a miss. Over-triage therefore lowers this metric, which keeps the
    trade-off visible.
    """
    return np.array([r == ref for r, ref in zip(recommended, reference, strict=True)])
