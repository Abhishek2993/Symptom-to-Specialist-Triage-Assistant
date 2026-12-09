"""Case-by-case verification of every red-flag rule (tests/redflags/cases.yaml)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import yaml

from triage.domain import Urgency
from triage.redflags.engine import assess
from triage.redflags.rules import RuleSet

CASES_PATH = Path(__file__).with_name("cases.yaml")
CASES: list[dict[str, Any]] = yaml.safe_load(CASES_PATH.read_text(encoding="utf-8"))["cases"]


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_case(ruleset: RuleSet, case: dict[str, Any]) -> None:
    result = assess(ruleset, case["answers"])
    fired = {r.id for r in result.fired}
    missing = set(case.get("fires", [])) - fired
    unexpected = set(case.get("not_fires", [])) & fired
    assert not missing, f"expected to fire but did not: {sorted(missing)}"
    assert not unexpected, f"fired but must not: {sorted(unexpected)}"
    if "urgency" in case:
        expected = None if case["urgency"] is None else Urgency[case["urgency"]]
        assert result.urgency is expected


def test_every_rule_has_positive_and_negative_cases(ruleset: RuleSet) -> None:
    positive = {rule_id for c in CASES for rule_id in c.get("fires", [])}
    negative = {rule_id for c in CASES for rule_id in c.get("not_fires", [])}
    all_ids = {r.id for r in ruleset.rules}
    assert all_ids - positive == set(), "rules without a positive case"
    assert all_ids - negative == set(), "rules without a negative case"
    assert (positive | negative) <= all_ids, "cases refer to unknown rules"


def test_case_names_are_unique() -> None:
    names = [c["name"] for c in CASES]
    assert len(names) == len(set(names))
