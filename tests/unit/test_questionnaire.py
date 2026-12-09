from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pytest
import yaml

from triage.data.ddxplus import DDXPlusRelease
from triage.features.encoding import FeatureSpace
from triage.models.naive_bayes import NaiveBayes
from triage.questionnaire.complaints import DEFAULT_COMPLAINTS_PATH, ComplaintGate, build
from triage.questionnaire.engine import (
    EIGPolicy,
    FixedOrderPolicy,
    InformationGain,
    QuestionSpace,
    RandomPolicy,
    StopRule,
    entropy,
    run,
)


@pytest.fixture
def setup(
    mini_release: DDXPlusRelease,
) -> tuple[FeatureSpace, QuestionSpace, NaiveBayes, np.ndarray]:  # type: ignore[type-arg]
    space = FeatureSpace(mini_release)
    patients = list(mini_release.patients("train"))
    complete = space.encode_patients(patients)
    nb = NaiveBayes(space).fit(complete, space.labels(patients))
    return space, QuestionSpace(space), nb, complete


def _blank(space: FeatureSpace) -> np.ndarray:  # type: ignore[type-arg]
    row = np.full(space.n_columns, np.nan, dtype=np.float32)
    row[:2] = [40.0, 0.0]
    return row


def test_start_and_askable(setup) -> None:  # type: ignore[no-untyped-def]
    space, q, _, complete = setup
    row = q.start(complete[0], "E_91")
    known = q.known(row)
    assert known[space.evidence_index["E_91"]] and known.sum() == 1
    askable = {space.evidences[e] for e in q.askable(row)}
    # Follow-ups of E_53 are not askable before E_53 is answered "yes".
    assert askable == {"E_53", "E_66", "E_201", "E_204"}
    row = q.reveal(row, space.evidence_index["E_53"], complete[0])
    assert {"E_55", "E_56"} <= {space.evidences[e] for e in q.askable(row)}


def test_reveal_no_settles_follow_ups(setup) -> None:  # type: ignore[no-untyped-def]
    space, q, _, complete = setup
    row = q.start(complete[1], "E_201")  # Pneumonia patient, no pain
    row = q.reveal(row, space.evidence_index["E_53"], complete[1])
    known = q.known(row)
    assert known[space.evidence_index["E_55"]] and known[space.evidence_index["E_56"]]


def test_child_complaint_reveals_ancestors(setup) -> None:  # type: ignore[no-untyped-def]
    space, q, _, complete = setup
    row = q.start(complete[0], "E_55")
    known = q.known(row)
    assert known[space.evidence_index["E_53"]] and known[space.evidence_index["E_55"]]


def _brute_force_gain(nb: NaiveBayes, row, cols, values) -> float:  # type: ignore[no-untyped-def]
    """Expected entropy reduction by enumerating every possible answer."""
    p = np.exp(nb.predict_log_proba(row[None, :])[0])
    expected = 0.0
    for value in values:
        answered = row.copy()
        answered[cols] = value
        log_joint = nb.predict_log_proba(answered[None, :])[0]
        # P(answer) = sum_c P(c) P(answer | c); recover it from the NB tables directly.
        lik = np.ones(len(p))
        for c, v in zip(cols, value, strict=True):
            index = nb._value_index(c, np.array([v], dtype=np.float32))[0]
            lik *= np.exp(nb.log_likelihood[c][:, index])
        p_answer = float(lik @ p)
        expected += p_answer * entropy(np.exp(log_joint))
    return entropy(p) - expected


def test_exact_gain_binary_and_ordinal(setup) -> None:  # type: ignore[no-untyped-def]
    space, q, nb, _ = setup
    gain = InformationGain(nb, q)
    row = _blank(space)
    rng = np.random.default_rng(0)
    for name in ("E_91", "E_66", "E_204"):
        e = space.evidence_index[name]
        cols = space.columns_of(name)
        levels = (
            [[0.0], [1.0]]
            if space.columns[cols[0]].kind == "binary"
            else [[float(i)] for i in range(len(space.columns[cols[0]].categories))]
        )
        assert gain.gains(row, [e], rng)[e] == pytest.approx(
            _brute_force_gain(nb, row, cols, levels), abs=1e-9
        )
    e56 = space.evidence_index["E_56"]
    cols = space.columns_of("E_56")
    scale = [[float(v)] for v in space.columns[cols[0]].categories]  # type: ignore[arg-type]
    expected = _brute_force_gain(nb, row, cols, scale)
    assert gain.gains(row, [e56], rng)[e56] == pytest.approx(expected, abs=1e-9)


def test_multi_choice_gain_close_to_enumeration(setup) -> None:  # type: ignore[no-untyped-def]
    space, q, nb, _ = setup
    gain = InformationGain(nb, q, mc_samples=4000)
    row = _blank(space)
    cols = space.columns_of("E_55")
    answers = [list(map(float, bits)) for bits in itertools.product([0, 1], repeat=len(cols))]
    expected = _brute_force_gain(nb, row, cols, answers)
    e = space.evidence_index["E_55"]
    assert gain.gains(row, [e], np.random.default_rng(1))[e] == pytest.approx(expected, abs=0.03)


def test_gains_non_negative(setup) -> None:  # type: ignore[no-untyped-def]
    _space, q, nb, complete = setup
    gain = InformationGain(nb, q)
    rng = np.random.default_rng(0)
    for i in range(len(complete)):
        row = q.start(complete[i], "E_91")
        scores = gain.gains(row, q.askable(row), rng)
        assert all(v >= -1e-9 for v in scores.values())


def test_policies_and_stop_reasons(setup) -> None:  # type: ignore[no-untyped-def]
    space, q, nb, complete = setup
    gain = InformationGain(nb, q, mc_samples=16)
    rng = np.random.default_rng(0)
    fixed = FixedOrderPolicy.from_prior(gain, rng)
    assert sorted(fixed.order) == list(range(len(space.evidences)))
    for policy in (EIGPolicy(gain), fixed, RandomPolicy()):
        t = run(q, policy, complete[0], "E_91", np.random.default_rng(0), StopRule(2))
        assert len(t.asked) == 2 and len(t.rows) == 3 and t.stopped_because == "budget"
        assert len(set(t.asked)) == 2 and "E_91" not in t.asked
    t = run(q, RandomPolicy(), complete[0], "E_91", rng, StopRule(max_questions=50))
    assert t.stopped_because == "no_questions_left"
    t = run(q, EIGPolicy(gain), complete[0], "E_91", rng, StopRule(50, confidence=0.0), gain)
    assert t.stopped_because == "confident" and not t.asked
    t = run(q, EIGPolicy(gain), complete[0], "E_91", rng, StopRule(50, min_gain=10.0))
    assert t.stopped_because == "no_information_left"


def test_simulated_answers_match_record(setup) -> None:  # type: ignore[no-untyped-def]
    _space, q, _nb, complete = setup
    t = run(q, RandomPolicy(), complete[2], "E_66", np.random.default_rng(3), StopRule(50))
    final = t.rows[-1]
    known_cols = ~np.isnan(final)
    np.testing.assert_array_equal(final[known_cols], complete[2][known_cols])
    assert known_cols.all()


def test_complaint_list_and_gate(mini_release: DDXPlusRelease, tmp_path: Path) -> None:
    result = build(mini_release)
    assert result.n_adult_train_patients == 4  # the 3-year-old is excluded
    assert {c.evidence for c in result.complaints} == {"E_91", "E_201", "E_66"}
    assert sum(c.adult_train_share for c in result.complaints) == pytest.approx(1.0)

    path = tmp_path / "complaints.yaml"
    path.write_text(yaml.safe_dump(result.model_dump()))
    gate = ComplaintGate(path)
    assert gate.check("E_91").in_scope
    assert not gate.check("E_55").in_scope
    assert not gate.check(None).in_scope


def test_shipped_complaint_list() -> None:
    if not DEFAULT_COMPLAINTS_PATH.exists():
        pytest.skip("complaint list not generated yet")
    gate = ComplaintGate()
    assert len(gate.list.complaints) == 93
    assert gate.check("E_53").in_scope  # pain is the commonest complaint
