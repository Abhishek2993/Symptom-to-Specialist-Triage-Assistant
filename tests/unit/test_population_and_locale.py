from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from triage.locale import LOCALES_DIR, NumberVerification, load_locale
from triage.population import Exclusion, check_population
from triage.redflags.rules import Action


@pytest.mark.parametrize(
    ("age", "pregnancy", "exclusions"),
    [
        (18, None, ()),
        (45, "no", ()),
        (17, None, (Exclusion.UNDER_18,)),
        (0, None, (Exclusion.UNDER_18,)),
        (30, "yes", (Exclusion.PREGNANT_OR_POSSIBLY,)),
        (30, "unsure", (Exclusion.PREGNANT_OR_POSSIBLY,)),  # conservative
        (16, "yes", (Exclusion.UNDER_18, Exclusion.PREGNANT_OR_POSSIBLY)),
        (120, None, ()),
    ],
)
def test_population_gate(
    age: int, pregnancy: str | None, exclusions: tuple[Exclusion, ...]
) -> None:
    decision = check_population(age, pregnancy)  # type: ignore[arg-type]
    assert decision.exclusions == exclusions
    assert decision.in_scope is (not exclusions)


@pytest.mark.parametrize(
    ("age", "pregnancy"), [(-1, None), (121, None), (True, None), (30, "maybe")]
)
def test_population_gate_rejects_bad_input(age: int, pregnancy: str | None) -> None:
    with pytest.raises(ValueError):
        check_population(age, pregnancy)  # type: ignore[arg-type]


@pytest.mark.parametrize("code", ["IN", "DE"])
def test_locales_load_and_are_confirmed(code: str) -> None:
    locale = load_locale(code)
    assert locale.code == code
    for contact in locale.emergency + locale.crisis + locale.non_emergency:
        assert contact.verification is NumberVerification.CONFIRMED, contact.label


def test_india_numbers() -> None:
    india = load_locale("IN")
    assert [c.number for c in india.emergency] == ["112", "108"]
    assert india.crisis[0].number == "14416"


def test_contacts_for_actions() -> None:
    germany = load_locale("DE")
    crisis = germany.contacts_for(Action.CRISIS_SUPPORT)
    assert crisis[0].number.startswith("0800")  # crisis line first ...
    assert crisis[-1].number == "112"  # ... emergency number still shown
    assert germany.contacts_for(Action.URGENT_CARE)[0].number == "116117"
    assert [c.number for c in germany.contacts_for(Action.EMERGENCY_CARE)] == ["112"]


def test_locale_code_must_match_file(tmp_path: Path) -> None:
    (tmp_path / "fr.yaml").write_text((LOCALES_DIR / "de.yaml").read_text())
    with pytest.raises(ValueError, match="does not match"):
        load_locale("FR", tmp_path)


def test_confirmed_number_needs_evidence(tmp_path: Path) -> None:
    text = (LOCALES_DIR / "de.yaml").read_text().replace("    checked_on: 2026-11-03\n", "", 1)
    (tmp_path / "de.yaml").write_text(text)
    with pytest.raises(ValidationError, match="checked_on"):
        load_locale("DE", tmp_path)
