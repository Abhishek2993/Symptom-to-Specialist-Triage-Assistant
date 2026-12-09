"""Load-time validation of the vocabulary and rule files, including gate soundness."""

from __future__ import annotations

import copy
import re
from pathlib import Path
from typing import Any

import pytest
import yaml
from pydantic import ValidationError

from triage.domain import Urgency
from triage.paths import RULES_DIR
from triage.redflags.rules import (
    Action,
    RuleSet,
    RuleSetError,
    Verification,
    compile_ruleset,
    load_ruleset,
)
from triage.redflags.soundness import check_gate_soundness
from triage.redflags.vocabulary import (
    ObservationError,
    Stage,
    VocabularyError,
    compile_vocabulary,
)

FINDINGS_RAW: dict[str, Any] = yaml.safe_load((RULES_DIR / "findings.v1.yaml").read_text())
RULES_RAW: dict[str, Any] = yaml.safe_load((RULES_DIR / "red_flags.v1.yaml").read_text())


def _compile(rules_raw: dict[str, Any], findings_raw: dict[str, Any] | None = None) -> RuleSet:
    vocabulary = compile_vocabulary(findings_raw or FINDINGS_RAW)
    return compile_ruleset(rules_raw, vocabulary, checksum="test")


# ------------------------------------------------------------------ the real files


def test_real_ruleset_loads(ruleset: RuleSet) -> None:
    assert ruleset.version == "1.0.0"
    assert ruleset.review_status == "draft"  # flip only after a documented clinician review
    assert len(ruleset.checksum) == 64
    assert len(ruleset.rules) == 24
    assert ruleset.rule("RF-MH-001").action is Action.CRISIS_SUPPORT
    assert ruleset.rule("RF-PAIN-001").level is Urgency.URGENT


def test_every_rule_cites_sources_and_explains_itself(ruleset: RuleSet) -> None:
    for rule in ruleset.rules:
        assert rule.sources, rule.id
        assert rule.rationale and rule.user_message, rule.id


_DIAGNOSIS_CLAIM = re.compile(
    r"\byou (have|are having|have had|had) (a |an )?"
    r"(heart attack|stroke|meningitis|sepsis|anaphylaxis|blood clot|embolism|bleed)"
    r"|diagnos",
)


def test_user_messages_never_claim_a_diagnosis(ruleset: RuleSet) -> None:
    for rule in ruleset.rules:
        assert not _DIAGNOSIS_CLAIM.search(rule.user_message.lower()), rule.id


def test_diagnosis_claim_detector() -> None:
    assert _DIAGNOSIS_CLAIM.search("you are having a heart attack")
    assert not _DIAGNOSIS_CLAIM.search("this can be a sign of a heart attack")


def test_source_verification_bookkeeping(ruleset: RuleSet) -> None:
    for source in ruleset.sources:
        if source.verification is not Verification.UNVERIFIED:
            assert source.checked_on is not None, source.id


def test_every_emergency_rule_has_at_least_one_checked_source(ruleset: RuleSet) -> None:
    """Gaps here are tracked in docs/progress/PHASE_1.md; the list must only shrink."""
    known_gaps = {"RF-NEURO-003", "RF-RESP-002", "RF-BLEED-002", "RF-ABD-001"}
    gaps = {
        rule.id
        for rule in ruleset.rules
        if rule.level is Urgency.EMERGENCY
        and all(s.verification is Verification.UNVERIFIED for s in rule.sources)
    }
    assert gaps <= known_gaps, f"new emergency rules without a checked source: {gaps - known_gaps}"


def test_checksum_changes_with_content(tmp_path: Path) -> None:
    findings = tmp_path / "f.yaml"
    rules = tmp_path / "r.yaml"
    findings.write_text((RULES_DIR / "findings.v1.yaml").read_text())
    rules.write_text((RULES_DIR / "red_flags.v1.yaml").read_text())
    first = load_ruleset(rules, findings).checksum
    rules.write_text(rules.read_text() + "\n# comment\n")
    assert load_ruleset(rules, findings).checksum != first


# ------------------------------------------------------------------ rule-file errors


def _mutated(path: list[Any], value: Any) -> dict[str, Any]:
    raw = copy.deepcopy(RULES_RAW)
    target = raw
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return raw


def _rule_index(rule_id: str) -> int:
    return next(i for i, r in enumerate(RULES_RAW["rules"]) if r["id"] == rule_id)


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (["rules", 0, "sources"], ["NOPE"], "unknown sources"),
        (["rules", 0, "when"], {"not": "chest_pain"}, "negation"),
        (["rules", 0, "when"], "no_such_finding", "unknown finding"),
        (["rules", 0, "when"], "pain_intensity", "is a scale"),
        (["rules", 0, "when"], {"finding": "chest_pain", "at_least": 3}, "needs a scale"),
        (["rules", 0, "when"], {"finding": "pain_intensity", "at_least": 11}, "outside"),
        (["rules", 0, "when"], {"finding": "pain_intensity", "at_least": 0}, "outside"),
        (["rules", 0, "action"], "urgent_care", "needs level URGENT"),
        (["rules", 1, "id"], "RF-CARD-001", "duplicate rule id"),
    ],
)
def test_rule_file_errors(path: list[Any], value: Any, message: str) -> None:
    with pytest.raises(RuleSetError, match=message):
        _compile(_mutated(path, value))


def test_crisis_action_requires_emergency_level() -> None:
    raw = _mutated(["rules", _rule_index("RF-PAIN-001"), "action"], "crisis_support")
    with pytest.raises(RuleSetError, match="needs level EMERGENCY"):
        _compile(raw)


def test_rule_without_sources_is_rejected() -> None:
    with pytest.raises(ValidationError):
        _compile(_mutated(["rules", 0, "sources"], []))


def test_unused_source_is_rejected() -> None:
    raw = copy.deepcopy(RULES_RAW)
    raw["sources"].append(
        {"id": "EXTRA", "citation": "An extra source.", "verification": "unverified"}
    )
    with pytest.raises(RuleSetError, match="cited by no rule"):
        _compile(raw)


def test_verified_source_needs_a_date() -> None:
    raw = copy.deepcopy(RULES_RAW)
    raw["sources"][0] = {**raw["sources"][0], "checked_on": None}
    with pytest.raises(ValidationError, match="checked_on"):
        _compile(raw)


def test_dead_question_is_rejected() -> None:
    raw = copy.deepcopy(RULES_RAW)
    raw["rules"] = [r for r in raw["rules"] if r["id"] != "RF-VASC-001"]
    with pytest.raises(RuleSetError, match="one_leg_swollen"):
        _compile(raw)


def test_gate_soundness_catches_hidden_rule() -> None:
    """The real bug found while writing v1: 'cannot finish a sentence' is only asked when
    breathless, so a rule that fires on it alone could never fire."""
    raw = _mutated(
        ["rules", _rule_index("RF-RESP-001"), "when"],
        {"any": ["cannot_speak_full_sentences", "blue_lips_or_skin"]},
    )
    with pytest.raises(RuleSetError, match="RF-RESP-001: hidden by gating"):
        _compile(raw)


def test_soundness_of_real_rules_reports_nothing(ruleset: RuleSet) -> None:
    assert check_gate_soundness([(r.id, r.when) for r in ruleset.rules], ruleset.vocabulary) == []


# ------------------------------------------------------------------ vocabulary errors


def _vocab_with(finding: dict[str, Any], *, first: bool = False) -> dict[str, Any]:
    raw = copy.deepcopy(FINDINGS_RAW)
    raw["findings"] = [finding, *raw["findings"]] if first else [*raw["findings"], finding]
    return raw


@pytest.mark.parametrize(
    ("finding", "message"),
    [
        ({"id": "x", "stage": "checklist", "text": "Some text"}, "need 'tier' and 'group'"),
        (
            {
                "id": "x",
                "stage": "checklist",
                "tier": "urgent",
                "group": "g",
                "text": "abc",
                "ask_if": "fever",
            },
            "no 'ask_if'",
        ),
        ({"id": "x", "stage": "followup", "kind": "scale", "text": "abc"}, "need 'min' and 'max'"),
        (
            {"id": "x", "stage": "followup", "kind": "scale", "min": 5, "max": 5, "text": "abc"},
            "below",
        ),
        ({"id": "x", "stage": "followup", "min": 0, "max": 5, "text": "abc"}, "only for scale"),
        ({"id": "x", "stage": "followup", "tier": "urgent", "text": "abc"}, "only for checklist"),
        ({"id": "Bad-Id", "stage": "followup", "text": "abc"}, "pattern"),
    ],
)
def test_vocabulary_field_errors(finding: dict[str, Any], message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        compile_vocabulary(_vocab_with(finding))


def test_gate_must_refer_backwards() -> None:
    finding = {"id": "early", "stage": "followup", "ask_if": "fever", "text": "abc"}
    with pytest.raises(VocabularyError, match="not defined earlier"):
        compile_vocabulary(_vocab_with(finding, first=True))


def test_duplicate_finding_id() -> None:
    with pytest.raises(VocabularyError, match="duplicate"):
        compile_vocabulary(_vocab_with({"id": "fever", "stage": "followup", "text": "abc"}))


def test_gate_on_scale_needs_at_least() -> None:
    finding = {"id": "x", "stage": "followup", "ask_if": "pain_intensity", "text": "abc"}
    with pytest.raises(VocabularyError, match="is a scale"):
        compile_vocabulary(_vocab_with(finding))


# ------------------------------------------------------------------ observation validation


@pytest.mark.parametrize(
    ("observations", "message"),
    [
        ({"nope": True}, "unknown finding"),
        ({"chest_pain": 1}, "expected yes/no"),
        ({"chest_pain": "unsure"}, "not an option"),
        ({"pain_intensity": True}, "expected an integer"),
        ({"pain_intensity": 11}, "outside"),
        ({"pain_intensity": -1}, "outside"),
    ],
)
def test_observation_errors(ruleset: RuleSet, observations: dict[str, Any], message: str) -> None:
    with pytest.raises(ObservationError, match=message):
        ruleset.vocabulary.validate_observations(observations)


def test_followups_accept_unsure(ruleset: RuleSet) -> None:
    ruleset.vocabulary.validate_observations({"stiff_neck": "unsure", "pain_intensity": "unsure"})


def test_vocabulary_partition(ruleset: RuleSet) -> None:
    vocab = ruleset.vocabulary
    assert len(vocab.checklist) + len(vocab.followups) == len(vocab.findings)
    assert all(f.stage is Stage.CHECKLIST for f in vocab.checklist)
    assert "chest_pain" in vocab and "nope" not in vocab
