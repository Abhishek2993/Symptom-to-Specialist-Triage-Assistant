"""Loading and validating the versioned red-flag rule set.

Everything that can be checked statically is checked at load time, so a broken rule file
fails loudly at startup and in CI instead of silently mis-triaging:

* every rule cites at least one source from the registry, and every source is used;
* conditions only use known findings, booleans as booleans and scales with valid thresholds;
* every finding in the vocabulary is used by at least one rule (no dead questions);
* question gating can never hide a rule (:mod:`triage.redflags.soundness`).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from triage.domain import Urgency
from triage.paths import RULES_DIR
from triage.redflags.logic import Condition, findings_in, parse_condition
from triage.redflags.soundness import check_gate_soundness
from triage.redflags.vocabulary import (
    Vocabulary,
    VocabularyError,
    check_condition,
    compile_vocabulary,
)

DEFAULT_RULES_PATH: Path = RULES_DIR / "red_flags.v1.yaml"
DEFAULT_FINDINGS_PATH: Path = RULES_DIR / "findings.v1.yaml"


class RuleSetError(ValueError):
    """The rule file is inconsistent with itself or with the vocabulary."""


class Action(StrEnum):
    EMERGENCY_CARE = "emergency_care"  # call the emergency number / go to the ED now
    CRISIS_SUPPORT = "crisis_support"  # crisis line now; emergency number if in danger
    URGENT_CARE = "urgent_care"  # see a doctor within 24 hours


class Verification(StrEnum):
    CONFIRMED = "confirmed"  # bibliographic details checked against the publisher or index
    SECONDARY = "secondary"  # content checked via secondary sources (e.g. NHS trust pages)
    UNVERIFIED = "unverified"  # from the author's knowledge; must be checked before review


class _RawSource(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^[A-Z0-9][A-Z0-9-]*$")
    citation: str = Field(min_length=10)
    url: str | None = None
    verification: Verification
    checked_on: date | None = None
    note: str = ""

    @model_validator(mode="after")
    def _checked_needs_date(self) -> Self:
        if self.verification is not Verification.UNVERIFIED and self.checked_on is None:
            raise ValueError(f"{self.id}: verified sources need 'checked_on'")
        return self


class _RawRule(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(pattern=r"^RF-[A-Z]+-\d{3}$")
    title: str = Field(min_length=3)
    level: Literal["EMERGENCY", "URGENT"]
    action: Action | None = None
    when: Any
    sources: list[str] = Field(min_length=1)
    rationale: str = Field(min_length=10)
    user_message: str = Field(min_length=10)


class _RawRuleFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str = Field(pattern=r"^\d+\.\d+\.\d+$")
    review_status: Literal["draft", "clinician_reviewed"]
    sources: list[_RawSource] = Field(min_length=1)
    rules: list[_RawRule] = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class Source:
    id: str
    citation: str
    url: str | None
    verification: Verification
    checked_on: date | None


@dataclass(frozen=True, slots=True)
class Rule:
    id: str
    title: str
    level: Urgency
    action: Action
    when: Condition
    sources: tuple[Source, ...]
    rationale: str
    user_message: str

    @property
    def findings(self) -> frozenset[str]:
        return findings_in(self.when)


@dataclass(frozen=True)
class RuleSet:
    version: str
    review_status: str
    vocabulary: Vocabulary
    rules: tuple[Rule, ...]
    sources: tuple[Source, ...]
    checksum: str  # sha256 over the rule file and the findings file, for traceability

    def rule(self, rule_id: str) -> Rule:
        for rule in self.rules:
            if rule.id == rule_id:
                return rule
        raise KeyError(rule_id)


def _default_action(level: Urgency) -> Action:
    return Action.EMERGENCY_CARE if level is Urgency.EMERGENCY else Action.URGENT_CARE


def compile_ruleset(rules_raw: object, vocabulary: Vocabulary, checksum: str) -> RuleSet:
    parsed = _RawRuleFile.model_validate(rules_raw)

    sources: dict[str, Source] = {}
    for raw_source in parsed.sources:
        if raw_source.id in sources:
            raise RuleSetError(f"duplicate source id {raw_source.id!r}")
        sources[raw_source.id] = Source(
            id=raw_source.id,
            citation=raw_source.citation,
            url=raw_source.url,
            verification=raw_source.verification,
            checked_on=raw_source.checked_on,
        )

    rules: list[Rule] = []
    seen_ids: set[str] = set()
    used_sources: set[str] = set()
    for raw in parsed.rules:
        if raw.id in seen_ids:
            raise RuleSetError(f"duplicate rule id {raw.id!r}")
        seen_ids.add(raw.id)
        level = Urgency[raw.level]
        action = raw.action or _default_action(level)
        if action is Action.URGENT_CARE and level is not Urgency.URGENT:
            raise RuleSetError(f"{raw.id}: action urgent_care needs level URGENT")
        if action in (Action.EMERGENCY_CARE, Action.CRISIS_SUPPORT) and level is not (
            Urgency.EMERGENCY
        ):
            raise RuleSetError(f"{raw.id}: action {action} needs level EMERGENCY")
        unknown_sources = [s for s in raw.sources if s not in sources]
        if unknown_sources:
            raise RuleSetError(f"{raw.id}: unknown sources {unknown_sources}")
        used_sources.update(raw.sources)
        try:
            condition = parse_condition(raw.when, where=f"{raw.id}.when")
            check_condition(condition, vocabulary, where=f"{raw.id}.when")
        except (ValueError, VocabularyError) as exc:
            raise RuleSetError(str(exc)) from exc
        rules.append(
            Rule(
                id=raw.id,
                title=raw.title,
                level=level,
                action=action,
                when=condition,
                sources=tuple(sources[s] for s in raw.sources),
                rationale=raw.rationale.strip(),
                user_message=raw.user_message.strip(),
            )
        )

    unused_sources = sorted(set(sources) - used_sources)
    if unused_sources:
        raise RuleSetError(f"sources cited by no rule: {unused_sources}")
    used_findings = frozenset().union(*(rule.findings for rule in rules))
    unused_findings = [f.id for f in vocabulary.findings if f.id not in used_findings]
    if unused_findings:
        raise RuleSetError(f"findings used by no rule (dead questions): {unused_findings}")
    problems = check_gate_soundness([(r.id, r.when) for r in rules], vocabulary)
    if problems:
        raise RuleSetError("question gating can hide red flags:\n  " + "\n  ".join(problems))

    return RuleSet(
        version=parsed.version,
        review_status=parsed.review_status,
        vocabulary=vocabulary,
        rules=tuple(rules),
        sources=tuple(sources.values()),
        checksum=checksum,
    )


def load_ruleset(
    rules_path: Path = DEFAULT_RULES_PATH, findings_path: Path = DEFAULT_FINDINGS_PATH
) -> RuleSet:
    rules_bytes = rules_path.read_bytes()
    findings_bytes = findings_path.read_bytes()
    checksum = hashlib.sha256(findings_bytes + b"\0" + rules_bytes).hexdigest()
    vocabulary = compile_vocabulary(yaml.safe_load(findings_bytes))
    return compile_ruleset(yaml.safe_load(rules_bytes), vocabulary, checksum)
