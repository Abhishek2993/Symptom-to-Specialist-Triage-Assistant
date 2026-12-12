"""Which facilities count as which specialist (``knowledge/facility_specialities.yaml``)."""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import cached_property, lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from triage.domain import Specialist
from triage.paths import KNOWLEDGE_DIR

DEFAULT_PATH: Path = KNOWLEDGE_DIR / "facility_specialities.yaml"


def _phrase_pattern(phrases: Iterable[str]) -> re.Pattern[str]:
    """Whole-word, case-insensitive match of any phrase (punctuation inside a phrase is literal)."""
    ordered = sorted({p.strip().lower() for p in phrases if p.strip()}, key=len, reverse=True)
    body = "|".join(re.escape(p).replace(r"\ ", r"\s+") for p in ordered)
    return re.compile(rf"(?<![\w.])(?:{body})(?![\w])", re.IGNORECASE)


class FacilityKnowledge(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: int
    osm_speciality: dict[str, Specialist]
    osm_excluded_speciality: frozenset[str]
    overture_category: dict[str, Specialist]
    overture_excluded_category: frozenset[str]
    overture_kept_category: frozenset[str]
    overture_generic_category: frozenset[str]
    osm_generic_speciality: frozenset[str]
    name_excluded: tuple[str, ...]
    name_excluded_unless_hospital: tuple[str, ...]
    name_keywords: dict[Specialist, tuple[str, ...]]
    name_keyword_exceptions: tuple[str, ...]

    @cached_property
    def _excluded(self) -> re.Pattern[str]:
        return _phrase_pattern(self.name_excluded)

    @cached_property
    def _excluded_unless_hospital(self) -> re.Pattern[str]:
        return _phrase_pattern(self.name_excluded_unless_hospital)

    @cached_property
    def _exceptions(self) -> re.Pattern[str]:
        return _phrase_pattern(self.name_keyword_exceptions)

    @cached_property
    def _keywords(self) -> dict[Specialist, re.Pattern[str]]:
        return {s: _phrase_pattern(words) for s, words in self.name_keywords.items()}

    # -- OpenStreetMap ---------------------------------------------------------------------

    def from_osm(self, speciality_tag: str | None) -> tuple[tuple[Specialist, ...], bool]:
        """Specialists from ``healthcare:speciality`` ("cardiology;paediatrics"), and whether
        the facility is out of scope (every listed speciality is excluded)."""
        values = self._osm_values(speciality_tag)
        found = _unique(self.osm_speciality[v] for v in values if v in self.osm_speciality)
        excluded = bool(values) and all(v in self.osm_excluded_speciality for v in values)
        return found, excluded

    def osm_other_speciality(self, speciality_tag: str | None) -> bool:
        """A listed speciality the app does not recommend (e.g. "gynaecology")."""
        values = self._osm_values(speciality_tag)
        return any(
            v not in self.osm_speciality
            and v not in self.osm_generic_speciality
            and v not in self.osm_excluded_speciality
            for v in values
        )

    @staticmethod
    def _osm_values(tag: str | None) -> list[str]:
        return [v.strip().lower() for v in (tag or "").split(";") if v.strip()]

    # -- Overture --------------------------------------------------------------------------

    def from_overture(
        self, primary: str | None, hierarchy: Iterable[str] = (), alternates: Iterable[str] = ()
    ) -> tuple[tuple[Specialist, ...], bool]:
        """Specialists from the taxonomy, and whether the primary category is out of scope."""
        path = [c for c in (*hierarchy, primary) if c]
        if primary in self.overture_excluded_category:
            excluded = True
        elif primary in self.overture_kept_category or primary in self.overture_category:
            excluded = False
        else:
            excluded = any(c in self.overture_excluded_category for c in path)
        found = _unique(
            self.overture_category[c] for c in (*path, *alternates) if c in self.overture_category
        )
        return found, excluded

    def overture_other_speciality(self, primary: str | None) -> bool:
        return bool(primary) and (
            primary not in self.overture_category and primary not in self.overture_generic_category
        )

    # -- Names -----------------------------------------------------------------------------

    def name_is_excluded(self, name: str | None, *, is_hospital: bool) -> bool:
        if not name:
            return False
        if self._excluded.search(name):
            return True
        says_hospital = is_hospital or re.search(r"\bhospital\b", name, re.IGNORECASE)
        return not says_hospital and bool(self._excluded_unless_hospital.search(name))

    def from_name(self, name: str | None) -> tuple[Specialist, ...]:
        if not name:
            return ()
        cleaned = self._exceptions.sub(" ", name)
        return tuple(s for s, pattern in self._keywords.items() if pattern.search(cleaned))


def _unique(items: Iterable[Specialist]) -> tuple[Specialist, ...]:
    return tuple(dict.fromkeys(items))


def load_facility_knowledge(path: Path = DEFAULT_PATH) -> FacilityKnowledge:
    with path.open(encoding="utf-8") as handle:
        return FacilityKnowledge.model_validate(yaml.safe_load(handle))


@lru_cache(maxsize=1)
def default_knowledge() -> FacilityKnowledge:
    return load_facility_knowledge()
