"""Pure-function red-flag assessment."""

from __future__ import annotations

from dataclasses import dataclass

from triage.domain import Urgency
from triage.redflags.logic import UNSURE, Observations, Truth, evaluate
from triage.redflags.rules import Action, Rule, RuleSet


def _by_severity(rules: list[Rule]) -> tuple[Rule, ...]:
    return tuple(sorted(rules, key=lambda r: (-r.level, r.id)))


@dataclass(frozen=True)
class RedFlagAssessment:
    """Outcome of evaluating every rule against the answers so far.

    * ``fired``: rules whose condition is TRUE.
    * ``possible``: (final assessments only) rules still UNKNOWN because the person answered
      "not sure" to one of their findings. They count towards urgency: an uncertain red flag
      is treated as present.
    * ``unresolved``: rules that unanswered questions could still fire. In a final assessment
      this is non-empty only after a short-circuit, and those rules do not count towards urgency
      (an EMERGENCY has already fired).
    """

    ruleset_version: str
    ruleset_checksum: str
    final: bool
    fired: tuple[Rule, ...]
    possible: tuple[Rule, ...]
    unresolved: tuple[Rule, ...]

    @property
    def urgency(self) -> Urgency | None:
        """Most urgent level among fired and possible rules; ``None`` if nothing applies."""
        levels = [r.level for r in self.fired + self.possible]
        return max(levels) if levels else None

    @property
    def actions(self) -> frozenset[Action]:
        return frozenset(r.action for r in self.fired + self.possible)

    @property
    def is_emergency(self) -> bool:
        return self.urgency is Urgency.EMERGENCY


def assess(
    ruleset: RuleSet, observations: Observations, *, final: bool = False
) -> RedFlagAssessment:
    """Evaluate every rule. Validates the observations against the vocabulary first.

    Pass ``final=True`` only once the screening is complete
    (:func:`triage.redflags.screening.finalize`); rules left UNKNOWN by a "not sure" answer
    then become ``possible``.
    """
    ruleset.vocabulary.validate_observations(observations)
    fired: list[Rule] = []
    unknown: list[Rule] = []
    for rule in ruleset.rules:
        truth = evaluate(rule.when, observations)
        if truth is Truth.TRUE:
            fired.append(rule)
        elif truth is Truth.UNKNOWN:
            unknown.append(rule)
    possible: list[Rule] = []
    if final:
        possible = [r for r in unknown if any(observations.get(f) == UNSURE for f in r.findings)]
        unknown = [r for r in unknown if r not in possible]
    return RedFlagAssessment(
        ruleset_version=ruleset.version,
        ruleset_checksum=ruleset.checksum,
        final=final,
        fired=_by_severity(fired),
        possible=_by_severity(possible),
        unresolved=_by_severity(unknown),
    )
