"""The red-flag finding vocabulary (``rules/findings.v1.yaml``).

A *finding* is one thing the screening can ask about. There are two stages:

* ``checklist`` - shown together on one screen ("Is any of this happening right now?").
  Every item gets an explicit yes/no answer; "not sure" is not offered.
* ``followup`` - single questions, asked in file order, only when their ``ask_if`` gate is
  open and the answer could still change the outcome of some rule.

The YAML is validated with pydantic, then compiled into plain frozen dataclasses with parsed
conditions.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from functools import cached_property
from typing import Any, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from triage.redflags.logic import (
    UNSURE,
    AllOf,
    AnswerValue,
    AnyOf,
    AtLeast,
    Condition,
    Observations,
    Present,
    findings_in,
    parse_condition,
)


class Stage(StrEnum):
    CHECKLIST = "checklist"
    FOLLOWUP = "followup"


class FindingKind(StrEnum):
    BOOLEAN = "boolean"
    SCALE = "scale"


class ChecklistTier(StrEnum):
    EMERGENCY = "emergency"  # "Is any of this happening right now?"
    URGENT = "urgent"  # "Do any of these apply to you?"


class VocabularyError(ValueError):
    """The findings file is inconsistent."""


class ObservationError(ValueError):
    """An answer does not fit the finding it is given for."""


class _RawFinding(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", populate_by_name=True)

    id: str = Field(pattern=r"^[a-z][a-z0-9_]*$")
    kind: FindingKind = FindingKind.BOOLEAN
    stage: Stage
    text: str = Field(min_length=3)
    help: str = ""
    group: str | None = None
    tier: ChecklistTier | None = None
    ask_if: Any = None
    scale_min: int | None = Field(default=None, alias="min")
    scale_max: int | None = Field(default=None, alias="max")

    @model_validator(mode="after")
    def _stage_rules(self) -> Self:
        if self.stage is Stage.CHECKLIST:
            if self.tier is None or self.group is None:
                raise ValueError(f"{self.id}: checklist items need 'tier' and 'group'")
            if self.ask_if is not None:
                raise ValueError(f"{self.id}: checklist items are always shown; no 'ask_if'")
            if self.kind is not FindingKind.BOOLEAN:
                raise ValueError(f"{self.id}: checklist items must be boolean")
        elif self.tier is not None:
            raise ValueError(f"{self.id}: 'tier' is only for checklist items")
        if self.kind is FindingKind.SCALE:
            if self.scale_min is None or self.scale_max is None:
                raise ValueError(f"{self.id}: scale findings need 'min' and 'max'")
            if self.scale_min >= self.scale_max:
                raise ValueError(f"{self.id}: 'min' must be below 'max'")
        elif self.scale_min is not None or self.scale_max is not None:
            raise ValueError(f"{self.id}: 'min'/'max' are only for scale findings")
        return self


class _RawVocabulary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    findings: list[_RawFinding] = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class Finding:
    id: str
    kind: FindingKind
    stage: Stage
    text: str
    help: str
    group: str | None
    tier: ChecklistTier | None
    ask_if: Condition | None
    scale_min: int | None
    scale_max: int | None

    @property
    def closed_value(self) -> AnswerValue:
        """Value assumed when the question is not asked because its gate is closed."""
        return False if self.kind is FindingKind.BOOLEAN else self.scale_min or 0

    @property
    def allows_unsure(self) -> bool:
        return self.stage is Stage.FOLLOWUP


@dataclass(frozen=True)
class Vocabulary:
    version: str
    findings: tuple[Finding, ...]

    @cached_property
    def by_id(self) -> Mapping[str, Finding]:
        return {f.id: f for f in self.findings}

    def __getitem__(self, finding_id: str) -> Finding:
        return self.by_id[finding_id]

    def __contains__(self, finding_id: object) -> bool:
        return finding_id in self.by_id

    @property
    def checklist(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.stage is Stage.CHECKLIST)

    @property
    def followups(self) -> tuple[Finding, ...]:
        return tuple(f for f in self.findings if f.stage is Stage.FOLLOWUP)

    def validate_observations(self, observations: Observations) -> None:
        """Raise :class:`ObservationError` if any answer does not fit its finding."""
        for finding_id, value in observations.items():
            if finding_id not in self:
                raise ObservationError(f"unknown finding {finding_id!r}")
            finding = self[finding_id]
            if value == UNSURE:
                if not finding.allows_unsure:
                    raise ObservationError(f"{finding_id}: 'not sure' is not an option here")
                continue
            if finding.kind is FindingKind.BOOLEAN:
                if not isinstance(value, bool):
                    raise ObservationError(f"{finding_id}: expected yes/no, got {value!r}")
            else:
                if isinstance(value, bool) or not isinstance(value, int):
                    raise ObservationError(f"{finding_id}: expected an integer, got {value!r}")
                assert finding.scale_min is not None and finding.scale_max is not None  # noqa: S101
                if not finding.scale_min <= value <= finding.scale_max:
                    raise ObservationError(
                        f"{finding_id}: {value} outside {finding.scale_min}..{finding.scale_max}"
                    )


def compile_vocabulary(raw: object) -> Vocabulary:
    parsed = _RawVocabulary.model_validate(raw)
    seen: set[str] = set()
    findings: list[Finding] = []
    for item in parsed.findings:
        if item.id in seen:
            raise VocabularyError(f"duplicate finding id {item.id!r}")
        ask_if = None
        if item.ask_if is not None:
            ask_if = parse_condition(item.ask_if, where=f"{item.id}.ask_if")
            # Gates may only look backwards, so walking the file in order is always possible.
            later_or_unknown = findings_in(ask_if) - seen
            if later_or_unknown:
                raise VocabularyError(
                    f"{item.id}: ask_if refers to {sorted(later_or_unknown)}, which are not "
                    "defined earlier in the file"
                )
        seen.add(item.id)
        findings.append(
            Finding(
                id=item.id,
                kind=item.kind,
                stage=item.stage,
                text=item.text,
                help=item.help,
                group=item.group,
                tier=item.tier,
                ask_if=ask_if,
                scale_min=item.scale_min,
                scale_max=item.scale_max,
            )
        )
    vocabulary = Vocabulary(version=parsed.version, findings=tuple(findings))
    for finding in vocabulary.findings:
        if finding.ask_if is not None:
            _check_condition_types(finding.ask_if, vocabulary, where=f"{finding.id}.ask_if")
    return vocabulary


def _check_condition_types(condition: Condition, vocabulary: Vocabulary, *, where: str) -> None:
    match condition:
        case Present(finding_id):
            if finding_id not in vocabulary:
                raise VocabularyError(f"{where}: unknown finding {finding_id!r}")
            if vocabulary[finding_id].kind is not FindingKind.BOOLEAN:
                raise VocabularyError(f"{where}: {finding_id} is a scale; use 'at_least'")
        case AtLeast(finding_id, threshold):
            if finding_id not in vocabulary:
                raise VocabularyError(f"{where}: unknown finding {finding_id!r}")
            finding = vocabulary[finding_id]
            if finding.kind is not FindingKind.SCALE:
                raise VocabularyError(f"{where}: 'at_least' needs a scale finding")
            assert finding.scale_min is not None and finding.scale_max is not None  # noqa: S101
            if not finding.scale_min < threshold <= finding.scale_max:
                raise VocabularyError(f"{where}: threshold {threshold} outside the scale range")
        case AllOf(children) | AnyOf(children):
            for child in children:
                _check_condition_types(child, vocabulary, where=where)


def check_condition(condition: Condition, vocabulary: Vocabulary, *, where: str) -> None:
    """Public entry point: raise :class:`VocabularyError` if a condition misuses findings."""
    _check_condition_types(condition, vocabulary, where=where)


def ids(findings: Iterable[Finding]) -> tuple[str, ...]:
    return tuple(f.id for f in findings)
