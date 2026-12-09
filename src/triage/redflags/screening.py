"""The red-flag screening flow: which question to ask next, and when to stop.

Order of a screening:

1. Confirmation questions for anything the free-text trip-wire flagged
   (:mod:`triage.redflags.tripwire`).
2. The checklist: every checklist item on one screen, each answered yes or no.
3. Follow-up questions, in file order, asked only if (a) the ``ask_if`` gate is open or
   uncertain, and (b) the answer could still change some unresolved rule, directly or by
   opening the gate of a later question that could.

The screening stops as soon as any EMERGENCY rule fires (short-circuit) or when no question
can change any rule. The state is the dict of answers; the server keeps nothing (ADR 0002).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass

from triage.domain import Urgency
from triage.redflags.engine import RedFlagAssessment, assess
from triage.redflags.logic import AnswerValue, Observations, Truth, evaluate, findings_in
from triage.redflags.rules import RuleSet
from triage.redflags.vocabulary import Finding


class ScreeningIncompleteError(RuntimeError):
    """``finalize`` was called while a question is still pending."""


@dataclass(frozen=True)
class ConfirmStep:
    """Ask one finding that the free text mentioned, to confirm it."""

    finding: Finding


@dataclass(frozen=True)
class ChecklistStep:
    """Show these checklist items together; unticked items are answered "no"."""

    items: tuple[Finding, ...]


@dataclass(frozen=True)
class QuestionStep:
    finding: Finding


@dataclass(frozen=True)
class ScreeningDone:
    short_circuited: bool  # stopped early because an EMERGENCY rule fired


Step = ConfirmStep | ChecklistStep | QuestionStep | ScreeningDone


def _emergency_fired(ruleset: RuleSet, observations: Observations) -> bool:
    return any(
        rule.level is Urgency.EMERGENCY and evaluate(rule.when, observations) is Truth.TRUE
        for rule in ruleset.rules
    )


def _relevant(ruleset: RuleSet, effective: Mapping[str, AnswerValue]) -> frozenset[str]:
    """Unanswered findings whose answer could still change some unresolved rule."""
    relevant: set[str] = set()
    for rule in ruleset.rules:
        if evaluate(rule.when, effective) is Truth.UNKNOWN:
            relevant |= {f for f in findings_in(rule.when) if f not in effective}
    # A finding also matters if it gates a later relevant question. Gates only look
    # backwards, so one reverse pass over the questionnaire order is enough.
    for finding in reversed(ruleset.vocabulary.findings):
        if finding.id in relevant and finding.ask_if is not None:
            relevant |= {f for f in findings_in(finding.ask_if) if f not in effective}
    return frozenset(relevant)


def _walk_followups(
    ruleset: RuleSet, observations: Observations
) -> tuple[Finding | None, dict[str, AnswerValue]]:
    """Return the next follow-up to ask (or None) and the answers with skipped ones closed."""
    effective: dict[str, AnswerValue] = dict(observations)
    for finding in ruleset.vocabulary.followups:
        if finding.id in effective:
            continue
        gate_closed = (
            finding.ask_if is not None and evaluate(finding.ask_if, effective) is Truth.FALSE
        )
        if gate_closed or finding.id not in _relevant(ruleset, effective):
            effective[finding.id] = finding.closed_value
            continue
        return finding, effective
    return None, effective


def next_step(ruleset: RuleSet, observations: Observations, *, confirm: Sequence[str] = ()) -> Step:
    """Decide what to ask next. ``confirm`` lists findings flagged in free text."""
    ruleset.vocabulary.validate_observations(observations)
    if _emergency_fired(ruleset, observations):
        return ScreeningDone(short_circuited=True)
    for finding_id in confirm:
        if finding_id not in observations:
            return ConfirmStep(ruleset.vocabulary[finding_id])
    missing_checklist = tuple(f for f in ruleset.vocabulary.checklist if f.id not in observations)
    if missing_checklist:
        return ChecklistStep(missing_checklist)
    finding, _ = _walk_followups(ruleset, observations)
    if finding is not None:
        return QuestionStep(finding)
    return ScreeningDone(short_circuited=False)


def checklist_answers(
    ruleset: RuleSet, ticked: Iterable[str], shown: Iterable[Finding] | None = None
) -> dict[str, AnswerValue]:
    """Convert a submitted checklist into answers: ticked items "yes", others "no"."""
    items = tuple(shown) if shown is not None else ruleset.vocabulary.checklist
    item_ids = {f.id for f in items}
    ticked_set = set(ticked)
    stray = ticked_set - item_ids
    if stray:
        raise ValueError(f"ticked items not on the checklist: {sorted(stray)}")
    return {f.id: f.id in ticked_set for f in items}


def finalize(ruleset: RuleSet, observations: Observations) -> dict[str, AnswerValue]:
    """Answers with every question that was legitimately skipped filled with its closed value."""
    step = next_step(ruleset, observations)
    if isinstance(step, ScreeningDone) and step.short_circuited:
        return dict(observations)
    if not isinstance(step, ScreeningDone):
        raise ScreeningIncompleteError(f"screening not finished; next step is {step!r}")
    _, effective = _walk_followups(ruleset, observations)
    return effective


@dataclass(frozen=True)
class ScreeningRun:
    answers: dict[str, AnswerValue]
    assessment: RedFlagAssessment
    questions_asked: int  # follow-up + confirmation questions (the checklist counts as one)
    short_circuited: bool


def run_screening(
    ruleset: RuleSet,
    answer: Callable[[Finding], AnswerValue],
    *,
    confirm: Sequence[str] = (),
    max_steps: int = 200,
) -> ScreeningRun:
    """Drive a full screening with an answering callback (used by tests and the simulator)."""
    answers: dict[str, AnswerValue] = {}
    asked = 0
    for _ in range(max_steps):
        step = next_step(ruleset, answers, confirm=confirm)
        match step:
            case ScreeningDone(short_circuited):
                final_answers = finalize(ruleset, answers)
                return ScreeningRun(
                    answers=final_answers,
                    assessment=assess(ruleset, final_answers, final=True),
                    questions_asked=asked,
                    short_circuited=short_circuited,
                )
            case ChecklistStep(items):
                ticked = [f.id for f in items if answer(f) is True]
                answers.update(checklist_answers(ruleset, ticked, shown=items))
                asked += 1
            case ConfirmStep(finding) | QuestionStep(finding):
                answers[finding.id] = answer(finding)
                asked += 1
    raise RuntimeError("screening did not terminate")  # pragma: no cover - guarded by tests
