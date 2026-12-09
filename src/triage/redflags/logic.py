"""Monotone rule conditions evaluated in three-valued (Kleene) logic.

A finding is TRUE, FALSE, or UNKNOWN (not asked yet, or the user answered "not sure").
Conditions are built only from ``all``, ``any``, "finding is present" and "scale value is at
least N". There is deliberately **no negation**: every condition is monotone, so

* a condition that is TRUE stays TRUE however the unknown findings are later answered, and
* answering more questions, or answering "yes" instead of "no", can never make a fired rule
  stop firing.

For monotone conditions Kleene evaluation is exact: the result is UNKNOWN exactly when the
unknowns could still make the condition either TRUE or FALSE. The property tests check this.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Final, Literal

UNSURE: Final = "unsure"
AnswerValue = bool | int | Literal["unsure"]
Observations = Mapping[str, AnswerValue]


class Truth(Enum):
    """Kleene truth value. Ordered FALSE < UNKNOWN < TRUE, so AND is min and OR is max."""

    FALSE = 0
    UNKNOWN = 1
    TRUE = 2


def kleene_and(values: Iterable[Truth]) -> Truth:
    return min(values, key=lambda t: t.value, default=Truth.TRUE)


def kleene_or(values: Iterable[Truth]) -> Truth:
    return max(values, key=lambda t: t.value, default=Truth.FALSE)


@dataclass(frozen=True, slots=True)
class Present:
    """A boolean finding is present (answered "yes")."""

    finding: str


@dataclass(frozen=True, slots=True)
class AtLeast:
    """A scale finding (e.g. pain 0-10) is at least ``threshold``."""

    finding: str
    threshold: int


@dataclass(frozen=True, slots=True)
class AllOf:
    children: tuple[Condition, ...]


@dataclass(frozen=True, slots=True)
class AnyOf:
    children: tuple[Condition, ...]


Condition = Present | AtLeast | AllOf | AnyOf


class ConditionSyntaxError(ValueError):
    """A rule condition in a YAML file does not follow the grammar."""


def parse_condition(raw: object, *, where: str = "condition") -> Condition:
    """Parse the YAML form of a condition.

    Grammar::

        condition := <finding_id>
                   | {all: [condition, ...]}
                   | {any: [condition, ...]}
                   | {finding: <finding_id>, at_least: <int>}
    """
    if isinstance(raw, str):
        if not raw:
            raise ConditionSyntaxError(f"{where}: empty finding id")
        return Present(raw)
    if not isinstance(raw, dict):
        raise ConditionSyntaxError(f"{where}: expected a finding id or a mapping, got {raw!r}")
    keys = set(raw)
    if keys == {"finding", "at_least"}:
        finding, threshold = raw["finding"], raw["at_least"]
        if not isinstance(finding, str) or not finding:
            raise ConditionSyntaxError(f"{where}: 'finding' must be a finding id")
        if not isinstance(threshold, int) or isinstance(threshold, bool):
            raise ConditionSyntaxError(f"{where}: 'at_least' must be an integer")
        return AtLeast(finding, threshold)
    if len(keys) == 1 and (key := next(iter(keys))) in ("all", "any"):
        children_raw = raw[key]
        if not isinstance(children_raw, list) or not children_raw:
            raise ConditionSyntaxError(f"{where}.{key}: expected a non-empty list")
        children = tuple(
            parse_condition(child, where=f"{where}.{key}[{i}]")
            for i, child in enumerate(children_raw)
        )
        return AllOf(children) if key == "all" else AnyOf(children)
    if "not" in keys:
        raise ConditionSyntaxError(
            f"{where}: negation is not supported; rule conditions must be monotone"
        )
    raise ConditionSyntaxError(f"{where}: unrecognised condition keys {sorted(keys)}")


def evaluate(condition: Condition, observations: Observations) -> Truth:
    match condition:
        case Present(finding):
            value = observations.get(finding)
            if value is True:
                return Truth.TRUE
            if value is False:
                return Truth.FALSE
            return Truth.UNKNOWN
        case AtLeast(finding, threshold):
            value = observations.get(finding)
            if isinstance(value, bool) or not isinstance(value, int):
                return Truth.UNKNOWN
            return Truth.TRUE if value >= threshold else Truth.FALSE
        case AllOf(children):
            return kleene_and(evaluate(child, observations) for child in children)
        case AnyOf(children):
            return kleene_or(evaluate(child, observations) for child in children)


def findings_in(condition: Condition) -> frozenset[str]:
    match condition:
        case Present(finding) | AtLeast(finding, _):
            return frozenset({finding})
        case AllOf(children) | AnyOf(children):
            return frozenset().union(*(findings_in(child) for child in children))


def thresholds_in(condition: Condition) -> dict[str, frozenset[int]]:
    """Every ``at_least`` threshold used per scale finding."""
    match condition:
        case Present(_):
            return {}
        case AtLeast(finding, threshold):
            return {finding: frozenset({threshold})}
        case AllOf(children) | AnyOf(children):
            merged: dict[str, frozenset[int]] = {}
            for child in children:
                for finding, values in thresholds_in(child).items():
                    merged[finding] = merged.get(finding, frozenset()) | values
            return merged
