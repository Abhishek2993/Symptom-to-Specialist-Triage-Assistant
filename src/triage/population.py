"""Intended-population gate (docs/INTENDED_USE.md, hazard H10).

The MVP is for adults who are not pregnant. People outside that population still get the
red-flag screening, because emergency signs are emergency signs for anyone, but they are not
routed through the adult-calibrated questionnaire and models. They are told to contact a
doctor directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal

ADULT_MIN_AGE = 18
MAX_PLAUSIBLE_AGE = 120

PregnancyAnswer = Literal["no", "yes", "unsure"]


class Exclusion(StrEnum):
    UNDER_18 = "under_18"
    PREGNANT_OR_POSSIBLY = "pregnant_or_possibly_pregnant"


@dataclass(frozen=True)
class PopulationDecision:
    exclusions: tuple[Exclusion, ...]

    @property
    def in_scope(self) -> bool:
        return not self.exclusions


def check_population(age: int, pregnancy: PregnancyAnswer | None) -> PopulationDecision:
    """``pregnancy`` is ``None`` when the question does not apply (not asked).

    "Not sure" about pregnancy is treated as possibly pregnant: the conservative choice.
    """
    if isinstance(age, bool) or not 0 <= age <= MAX_PLAUSIBLE_AGE:
        raise ValueError(f"age must be between 0 and {MAX_PLAUSIBLE_AGE}, got {age!r}")
    if pregnancy not in (None, "no", "yes", "unsure"):
        raise ValueError(f"unexpected pregnancy answer {pregnancy!r}")
    exclusions: list[Exclusion] = []
    if age < ADULT_MIN_AGE:
        exclusions.append(Exclusion.UNDER_18)
    if pregnancy in ("yes", "unsure"):
        exclusions.append(Exclusion.PREGNANT_OR_POSSIBLY)
    return PopulationDecision(tuple(exclusions))
