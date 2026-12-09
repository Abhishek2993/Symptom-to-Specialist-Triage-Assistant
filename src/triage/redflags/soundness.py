"""Static proof that question gating can never hide a red flag.

Follow-up questions are only asked when their ``ask_if`` gate is open; otherwise their answer
is assumed to be "no". That saves questions, but a badly designed gate could make a rule
impossible to trigger. Example: the anaphylaxis rule needs "hives" and "light-headed", but
"hives" is only asked after "breathless".

For every rule this module enumerates all combinations of the findings the rule depends on,
including the findings their gates depend on. For every combination where the rule is TRUE
when the person's full state is known, it simulates the gated questionnaire and checks that
the rule is still TRUE. Rules depend on few findings, so the enumeration is small and exact.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import product

from triage.redflags.logic import (
    AnswerValue,
    Condition,
    Truth,
    evaluate,
    findings_in,
    thresholds_in,
)
from triage.redflags.vocabulary import FindingKind, Stage, Vocabulary

MAX_VARIABLES = 16


def _closure(condition: Condition, vocabulary: Vocabulary) -> list[str]:
    """Findings in ``condition`` plus, transitively, the findings their gates use."""
    pending = list(findings_in(condition))
    seen: set[str] = set()
    while pending:
        finding_id = pending.pop()
        if finding_id in seen:
            continue
        seen.add(finding_id)
        gate = vocabulary[finding_id].ask_if
        if gate is not None:
            pending.extend(findings_in(gate))
    order = {f.id: i for i, f in enumerate(vocabulary.findings)}
    return sorted(seen, key=order.__getitem__)


def _domain(finding_id: str, vocabulary: Vocabulary, thresholds: frozenset[int]) -> list[int]:
    finding = vocabulary[finding_id]
    assert finding.scale_min is not None and finding.scale_max is not None  # noqa: S101
    values = {finding.scale_min, finding.scale_max}
    for t in thresholds:
        values |= {t - 1, t}
    return sorted(v for v in values if finding.scale_min <= v <= finding.scale_max)


def simulate_gating(
    variables: Sequence[str], full_state: dict[str, AnswerValue], vocabulary: Vocabulary
) -> dict[str, AnswerValue]:
    """What the questionnaire would observe: real answers where asked, closed values elsewhere."""
    observed: dict[str, AnswerValue] = {}
    for finding_id in variables:  # already in questionnaire order
        finding = vocabulary[finding_id]
        gate = finding.ask_if
        if finding.stage is Stage.CHECKLIST or gate is None:
            observed[finding_id] = full_state[finding_id]
        elif evaluate(gate, observed) is Truth.FALSE:
            observed[finding_id] = finding.closed_value
        else:
            observed[finding_id] = full_state[finding_id]
    return observed


def check_gate_soundness(
    rules: Sequence[tuple[str, Condition]], vocabulary: Vocabulary
) -> list[str]:
    """Return one message per rule that gating could hide (empty list = sound)."""
    all_thresholds: dict[str, frozenset[int]] = {}
    for _, condition in rules:
        for finding_id, values in thresholds_in(condition).items():
            all_thresholds[finding_id] = all_thresholds.get(finding_id, frozenset()) | values
    for finding in vocabulary.findings:
        if finding.ask_if is not None:
            for finding_id, values in thresholds_in(finding.ask_if).items():
                all_thresholds[finding_id] = all_thresholds.get(finding_id, frozenset()) | values

    problems: list[str] = []
    for rule_id, condition in rules:
        variables = _closure(condition, vocabulary)
        if len(variables) > MAX_VARIABLES:
            problems.append(f"{rule_id}: depends on {len(variables)} findings; too many to verify")
            continue
        domains: list[list[AnswerValue]] = [
            [False, True]
            if vocabulary[v].kind is FindingKind.BOOLEAN
            else list(_domain(v, vocabulary, all_thresholds.get(v, frozenset())))
            for v in variables
        ]
        for combination in product(*domains):
            full_state = dict(zip(variables, combination, strict=True))
            if evaluate(condition, full_state) is not Truth.TRUE:
                continue
            observed = simulate_gating(variables, full_state, vocabulary)
            if evaluate(condition, observed) is not Truth.TRUE:
                hidden = sorted(k for k in variables if observed[k] != full_state[k])
                problems.append(
                    f"{rule_id}: hidden by gating when {full_state}; never asked: {hidden}"
                )
                break
    return problems
