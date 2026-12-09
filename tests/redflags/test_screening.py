"""Tests for the screening flow, including end-to-end safety properties."""

from __future__ import annotations

from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from triage.domain import Urgency
from triage.redflags.engine import assess
from triage.redflags.logic import UNSURE, AnswerValue
from triage.redflags.rules import Action, RuleSet
from triage.redflags.screening import (
    ChecklistStep,
    ConfirmStep,
    QuestionStep,
    ScreeningDone,
    ScreeningIncompleteError,
    checklist_answers,
    finalize,
    next_step,
    run_screening,
)
from triage.redflags.vocabulary import Finding, FindingKind


def _all_no(ruleset: RuleSet, **overrides: AnswerValue) -> dict[str, AnswerValue]:
    """Checklist answered with every item unticked, plus overrides."""
    answers = checklist_answers(ruleset, [])
    answers.update(overrides)
    return answers


# ------------------------------------------------------------------ step sequence


def test_first_step_is_the_full_checklist(ruleset: RuleSet) -> None:
    step = next_step(ruleset, {})
    assert isinstance(step, ChecklistStep)
    assert step.items == ruleset.vocabulary.checklist


def test_confirmation_questions_come_first(ruleset: RuleSet) -> None:
    step = next_step(ruleset, {}, confirm=["chest_pain"])
    assert isinstance(step, ConfirmStep) and step.finding.id == "chest_pain"
    step = next_step(ruleset, {"chest_pain": False}, confirm=["chest_pain"])
    assert isinstance(step, ChecklistStep)
    assert "chest_pain" not in {f.id for f in step.items}


def test_all_negative_checklist_asks_only_fever_then_pain(ruleset: RuleSet) -> None:
    answers = _all_no(ruleset)
    step = next_step(ruleset, answers)
    assert isinstance(step, QuestionStep) and step.finding.id == "fever"
    answers["fever"] = False
    step = next_step(ruleset, answers)
    assert isinstance(step, QuestionStep) and step.finding.id == "pain_intensity"
    answers["pain_intensity"] = 2
    assert next_step(ruleset, answers) == ScreeningDone(short_circuited=False)


def test_gated_questions_follow_their_gate(ruleset: RuleSet) -> None:
    answers = _all_no(ruleset, chest_pain=True)
    step = next_step(ruleset, answers)
    assert isinstance(step, QuestionStep) and step.finding.id == "chest_pain_spreading"


def test_emergency_short_circuits(ruleset: RuleSet) -> None:
    assert next_step(ruleset, {"throat_swelling": True}) == ScreeningDone(short_circuited=True)
    # ... but an URGENT rule does not: an emergency may still be present.
    step = next_step(ruleset, _all_no(ruleset, coughing_blood=True))
    assert isinstance(step, QuestionStep)


def test_irrelevant_followups_are_skipped(ruleset: RuleSet) -> None:
    # Breathless + hives already fires anaphylaxis -> short-circuit, nothing more to ask.
    answers = _all_no(ruleset, breathlessness=True, hives_or_widespread_rash=True)
    assert next_step(ruleset, answers) == ScreeningDone(short_circuited=True)


def test_finalize_requires_a_finished_screening(ruleset: RuleSet) -> None:
    with pytest.raises(ScreeningIncompleteError):
        finalize(ruleset, _all_no(ruleset))


def test_finalize_closes_skipped_questions(ruleset: RuleSet) -> None:
    answers = _all_no(ruleset, fever=False, pain_intensity=0)
    final = finalize(ruleset, answers)
    assert final["chest_pain_spreading"] is False  # gate closed
    assert final["stiff_neck"] is False
    assert assess(ruleset, final, final=True).urgency is None


def test_checklist_answers_rejects_stray_items(ruleset: RuleSet) -> None:
    with pytest.raises(ValueError, match="not on the checklist"):
        checklist_answers(ruleset, ["fever"])


def test_invalid_answers_are_rejected_before_anything_else(ruleset: RuleSet) -> None:
    with pytest.raises(ValueError, match="unknown finding"):
        next_step(ruleset, {"made_up": True})


# ------------------------------------------------------------------ "not sure"


def test_unsure_on_a_red_flag_question_counts_as_possible(ruleset: RuleSet) -> None:
    def answer(f: Finding) -> AnswerValue:
        return {"fever": True, "stiff_neck": UNSURE}.get(
            f.id, 0 if f.kind is FindingKind.SCALE else False
        )

    run = run_screening(ruleset, answer)
    assert [r.id for r in run.assessment.possible] == ["RF-INF-001"]
    assert run.assessment.urgency is Urgency.EMERGENCY
    assert not run.assessment.fired


def test_short_circuit_does_not_invent_possible_rules(ruleset: RuleSet) -> None:
    run = run_screening(ruleset, lambda f: f.id == "chest_pain" or f.id == "cold_sweat")
    assert run.short_circuited
    assert run.assessment.possible == ()
    assert Action.CRISIS_SUPPORT not in run.assessment.actions
    assert {"RF-CARD-001", "RF-CARD-003"} <= {r.id for r in run.assessment.fired}


def test_crisis_support_action(ruleset: RuleSet) -> None:
    run = run_screening(ruleset, lambda f: f.id == "suicidal_thoughts")
    assert run.assessment.actions == {Action.CRISIS_SUPPORT}


# ------------------------------------------------------------------ end-to-end properties


@st.composite
def full_states(draw: Any, ruleset: RuleSet, allow_unsure: bool = False) -> dict[str, AnswerValue]:
    """A complete (possibly implausible) patient state over the whole vocabulary."""
    state: dict[str, AnswerValue] = {}
    for finding in ruleset.vocabulary.findings:
        if finding.kind is FindingKind.SCALE:
            assert finding.scale_min is not None and finding.scale_max is not None
            value: AnswerValue = draw(st.integers(finding.scale_min, finding.scale_max))
        else:
            # Skew towards "no" so that realistic, mostly-negative states are common.
            value = draw(st.sampled_from([False, False, False, True]))
        if allow_unsure and finding.allows_unsure and draw(st.integers(0, 9)) == 0:
            value = UNSURE
        state[finding.id] = value
    return state


def _oracle(state: dict[str, AnswerValue]) -> Any:
    return lambda finding: state[finding.id]


_SETTINGS = settings(max_examples=1500, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@_SETTINGS
@given(data=st.data())
def test_screening_never_misses_a_red_flag(ruleset: RuleSet, data: st.DataObject) -> None:
    """The gated, short-circuiting screening reaches the same urgency as knowing everything."""
    state = data.draw(full_states(ruleset))
    run = run_screening(ruleset, _oracle(state))
    truth = assess(ruleset, state, final=True)
    assert run.assessment.urgency == truth.urgency
    if not run.short_circuited:
        assert {r.id for r in run.assessment.fired} == {r.id for r in truth.fired}
    # Bounded effort: checklist + at most every follow-up once.
    assert run.questions_asked <= 1 + len(ruleset.vocabulary.followups)


@_SETTINGS
@given(data=st.data())
def test_unsure_never_lowers_urgency_compared_to_no(ruleset: RuleSet, data: st.DataObject) -> None:
    state = data.draw(full_states(ruleset, allow_unsure=True))
    as_no = {k: (False if v == UNSURE and not isinstance(v, int) else v) for k, v in state.items()}
    for finding in ruleset.vocabulary.findings:
        if state[finding.id] == UNSURE and finding.kind is FindingKind.SCALE:
            as_no[finding.id] = finding.scale_min or 0
    with_unsure = run_screening(ruleset, _oracle(state)).assessment.urgency
    with_no = run_screening(ruleset, _oracle(as_no)).assessment.urgency
    assert (with_unsure or -1) >= (with_no or -1)


@_SETTINGS
@given(data=st.data())
def test_a_new_yes_never_lowers_urgency(ruleset: RuleSet, data: st.DataObject) -> None:
    state = data.draw(full_states(ruleset))
    booleans = [f.id for f in ruleset.vocabulary.findings if state[f.id] is False]
    if not booleans:
        return
    flipped = dict(state)
    flipped[data.draw(st.sampled_from(booleans))] = True
    before = run_screening(ruleset, _oracle(state)).assessment.urgency
    after = run_screening(ruleset, _oracle(flipped)).assessment.urgency
    assert (after or -1) >= (before or -1)


def test_screening_effort_summary(ruleset: RuleSet) -> None:
    """Documented effort: an all-negative person answers the checklist plus 2 questions."""
    run = run_screening(ruleset, lambda f: 0 if f.kind is FindingKind.SCALE else False)
    assert run.questions_asked == 3
    assert run.assessment.urgency is None
