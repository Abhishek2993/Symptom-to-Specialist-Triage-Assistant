"""Hybrid assessment: rules + classifier decide; retrieval + LLM explain (ADRs 0001, 0003, 0008).

* **Urgency** = max(red-flag level, risk-weighted classifier level, LLM escalation). The LLM
  escalation is at most one level above the others, and only from a warning sign that
  ``guards.verify_warning`` confirmed in a cited passage. Nothing can lower urgency.
* **Specialist** comes from the reviewed condition map (``triage.specialist``); the LLM has no
  say, except that an escalation to EMERGENCY routes to emergency medicine like any other.
* **Red-flag EMERGENCY** answers immediately: no candidates are explained, no LLM is called.
* **Candidates** are the classifier's most likely conditions with probability of at least
  ``min_probability`` (at most ``max_candidates``, always at least one). Conditions the model
  considers very unlikely are not shown as "possible explanations".
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from triage.domain import Specialist, Urgency
from triage.explain.explainer import Explainer, Explanation
from triage.knowledge.conditions import ConditionMap
from triage.models.base import FloatArray
from triage.specialist import recommend_specialists
from triage.urgency.policy import RiskThresholds, model_urgency


@dataclass(frozen=True)
class Candidate:
    condition: str
    probability: float


@dataclass(frozen=True)
class CandidatePolicy:
    max_candidates: int = 4
    min_probability: float = 0.05


def select_candidates(
    probs: FloatArray, classes: Sequence[str], policy: CandidatePolicy = CandidatePolicy()
) -> list[Candidate]:
    order = np.argsort(-probs, kind="stable")[: policy.max_candidates]
    chosen = [Candidate(classes[i], float(probs[i])) for i in order]
    return [c for k, c in enumerate(chosen) if k == 0 or c.probability >= policy.min_probability]


def escalate(base: Urgency, explanations: Sequence[Explanation]) -> Urgency:
    """One level up if any explanation carries a verified warning sign; never down."""
    if any(e.warning is not None for e in explanations):
        return Urgency(min(int(base) + 1, int(Urgency.EMERGENCY)))
    return base


@dataclass
class Assessment:
    urgency: Urgency
    specialist: Specialist
    candidates: list[Candidate]
    explanations: list[Explanation] = field(default_factory=list)
    red_flag_level: Urgency | None = None
    model_level: Urgency | None = None
    llm_escalated: bool = False
    short_circuited: bool = False  # red-flag EMERGENCY: nothing else ran


def assess(
    probs: FloatArray,
    classes: Sequence[str],
    levels: Sequence[int] | np.ndarray,
    thresholds: RiskThresholds,
    condition_map: ConditionMap,
    red_flag_level: Urgency | None,
    *,
    explainer: Explainer | None = None,
    symptoms: Sequence[str] = (),
    risk_factors: Sequence[str] = (),
    candidate_policy: CandidatePolicy = CandidatePolicy(),
) -> Assessment:
    level_array = np.asarray(levels, dtype=np.int64)
    if red_flag_level == Urgency.EMERGENCY:
        return Assessment(
            Urgency.EMERGENCY,
            Specialist.EMERGENCY_MEDICINE,
            [],
            red_flag_level=red_flag_level,
            short_circuited=True,
        )
    model_level = Urgency(int(model_urgency(probs[None, :], level_array, thresholds)[0]))
    base = max(model_level, red_flag_level) if red_flag_level is not None else model_level
    candidates = select_candidates(probs, classes, candidate_policy)
    explanations = (
        [explainer.explain(c.condition, symptoms, risk_factors) for c in candidates]
        if explainer is not None
        else []
    )
    final = escalate(base, explanations)
    specialist = recommend_specialists(
        probs[None, :], np.array([int(final)]), classes, condition_map
    )[0]
    return Assessment(
        final,
        specialist,
        candidates,
        explanations,
        red_flag_level=red_flag_level,
        model_level=model_level,
        llm_escalated=final > base,
    )
