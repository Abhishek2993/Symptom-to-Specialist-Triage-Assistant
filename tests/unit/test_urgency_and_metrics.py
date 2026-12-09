from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from triage.domain import Specialist, Urgency
from triage.evaluation import metrics as m
from triage.knowledge.conditions import load_condition_map
from triage.specialist import recommend_specialists, reference_specialist, specialist_match
from triage.urgency.policy import (
    RiskThresholds,
    class_levels,
    combine,
    model_urgency,
    reference_from_severity,
    risk_scores,
    tune_thresholds,
)

R, U, E = int(Urgency.ROUTINE), int(Urgency.URGENT), int(Urgency.EMERGENCY)
LEVELS = np.array([R, U, E], dtype=np.int64)  # three toy classes


def test_risk_scores_and_model_urgency() -> None:
    probs = np.array([[0.9, 0.08, 0.02], [0.5, 0.45, 0.05], [0.6, 0.1, 0.3]])
    p_e, p_u = risk_scores(probs, LEVELS)
    np.testing.assert_allclose(p_e, [0.02, 0.05, 0.3])
    np.testing.assert_allclose(p_u, [0.1, 0.5, 0.4])
    levels = model_urgency(probs, LEVELS, RiskThresholds(emergency=0.2, urgent=0.3))
    assert list(levels) == [R, U, E]


def test_combine_takes_the_most_urgent() -> None:
    model = np.array([R, U, E, R], dtype=np.int64)
    flags = np.array([-1, E, R, U], dtype=np.int64)
    assert list(combine(model, flags)) == [R, E, E, U]
    assert combine(model, None) is model


@pytest.mark.parametrize(("e", "u"), [(0.0, 0.5), (0.5, 1.5), (-0.1, 0.2)])
def test_thresholds_validated(e: float, u: float) -> None:
    with pytest.raises(ValueError):
        RiskThresholds(emergency=e, urgent=u)


@settings(max_examples=60, deadline=None)
@given(
    seed=st.integers(0, 10_000),
    target_e=st.floats(0.5, 1.0),
    target_u=st.floats(0.5, 1.0),
)
def test_tuned_thresholds_meet_targets(seed: int, target_e: float, target_u: float) -> None:
    rng = np.random.default_rng(seed)
    n = 300
    probs = rng.dirichlet(np.ones(3), size=n)
    reference = rng.integers(0, 3, size=n)
    reference[:3] = [R, U, E]  # every level present
    t = tune_thresholds(
        probs, reference, LEVELS, emergency_sensitivity=target_e, urgent_sensitivity=target_u
    )
    predicted = model_urgency(probs, LEVELS, t)
    emergency = reference == E
    assert (predicted[emergency] == E).mean() >= target_e - 1e-9
    urgent_plus = reference >= U
    assert (predicted[urgent_plus] >= U).mean() >= target_u - 1e-9


def test_tuning_without_positives_raises() -> None:
    probs = np.full((4, 3), 1 / 3)
    with pytest.raises(ValueError, match="no positive"):
        tune_thresholds(
            probs,
            np.zeros(4, dtype=np.int64),
            LEVELS,
            emergency_sensitivity=0.9,
            urgent_sensitivity=0.9,
        )


def test_reference_from_severity() -> None:
    severity = np.array([1, 2, 3, 4, 5], dtype=np.int64)
    assert list(reference_from_severity(severity)) == [E, E, U, R, R]


def test_class_levels_and_specialists() -> None:
    cmap = load_condition_map()
    classes = ("URTI", "Pulmonary embolism", "Pneumonia")
    levels = class_levels(classes, cmap)
    assert levels[1] == E and levels[0] == R
    with pytest.raises(KeyError):
        class_levels(("Not a condition",), cmap)

    probs = np.array([[0.9, 0.05, 0.05], [0.4, 0.3, 0.3], [0.9, 0.05, 0.05]])
    urgency = np.array([R, R, E], dtype=np.int64)
    rec = recommend_specialists(probs, urgency, classes, cmap, min_confidence=0.5)
    assert rec[0] == cmap.by_name()["URTI"].primary_specialist
    assert rec[1] == Specialist.GENERAL_PHYSICIAN  # unsure -> generalist
    assert rec[2] == Specialist.EMERGENCY_MEDICINE
    ref = [reference_specialist("URTI", cmap)] * 3
    assert list(specialist_match(rec, ref)) == [True, rec[1] == ref[1], False]


def test_top_k_hits() -> None:
    probs = np.array([[0.5, 0.3, 0.2], [0.1, 0.2, 0.7], [0.4, 0.35, 0.25]])
    labels = np.array([0, 1, 2])
    assert list(m.top_k_hits(probs, labels, 1)) == [True, False, False]
    assert list(m.top_k_hits(probs, labels, 2)) == [True, True, False]
    assert m.top_k_hits(probs, labels, 10).all()


def test_nll_and_ece() -> None:
    perfect = np.eye(3)
    labels = np.arange(3)
    assert m.nll_terms(perfect, labels).max() < 1e-9
    assert m.expected_calibration_error(perfect, labels) == pytest.approx(0.0)
    # Always 0.6 confident, never right: ECE is 0.6.
    probs = np.tile([0.6, 0.2, 0.2], (10, 1))
    assert m.expected_calibration_error(probs, np.ones(10, dtype=np.int64)) == pytest.approx(0.6)


def test_triage_indicators_and_confusion() -> None:
    reference = np.array([E, E, U, R, R], dtype=np.int64)
    predicted = np.array([E, R, R, U, R], dtype=np.int64)
    ind = m.triage_indicators(predicted, reference)
    assert list(ind.under) == [False, True, True, False, False]
    assert list(ind.over) == [False, False, False, True, False]
    assert list(ind.dangerous_under) == [False, True, False, False, False]
    assert list(ind.emergency_hit) == [True, False]
    confusion = m.urgency_confusion(predicted, reference)
    assert confusion.sum() == 5 and confusion[E, R] == 1 and confusion[R, U] == 1


def test_bootstrap() -> None:
    values = np.array([1.0] * 30 + [0.0] * 70)
    est = m.bootstrap_mean(values, n_resamples=500, seed=1)
    assert est.value == pytest.approx(0.3)
    assert est.low < 0.3 < est.high and est.n == 100
    assert est.format().startswith("30.0% [")
    assert m.bootstrap_mean(np.array([])).format() == "n/a"
    stat = m.bootstrap_statistic(lambda idx: float(values[idx].mean()), 100, seed=1)
    assert stat.low < stat.value < stat.high
