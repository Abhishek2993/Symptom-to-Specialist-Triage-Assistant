"""Loader and validator for ``knowledge/conditions.yaml``."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from triage.domain import Specialist, Urgency
from triage.paths import KNOWLEDGE_DIR

DEFAULT_CONDITIONS_PATH: Path = KNOWLEDGE_DIR / "conditions.yaml"


class ConditionKnowledge(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(min_length=1)
    reference_urgency: Literal["EMERGENCY", "URGENT", "ROUTINE"]
    primary_specialist: Specialist
    alternatives: tuple[Specialist, ...] = ()
    pediatric_predominant: bool = False
    notes: str = ""

    @property
    def urgency(self) -> Urgency:
        """Reference-standard urgency for a typical adult presentation (docs/EVALUATION.md)."""
        return Urgency[self.reference_urgency]

    @model_validator(mode="after")
    def _primary_not_in_alternatives(self) -> ConditionKnowledge:
        if self.primary_specialist in self.alternatives:
            raise ValueError(f"{self.name}: primary specialist repeated in alternatives")
        return self


class ConditionMap(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version: str
    review_status: Literal["draft", "clinician_reviewed"]
    conditions: tuple[ConditionKnowledge, ...]

    @model_validator(mode="after")
    def _unique_names(self) -> ConditionMap:
        names = [c.name for c in self.conditions]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"Duplicate condition names: {duplicates}")
        return self

    def by_name(self) -> dict[str, ConditionKnowledge]:
        return {c.name: c for c in self.conditions}

    def diff_against(self, dataset_names: Iterable[str]) -> tuple[set[str], set[str]]:
        """Return ``(missing_from_map, unknown_to_dataset)`` versus a dataset's names."""
        mapped = {c.name for c in self.conditions}
        dataset = set(dataset_names)
        return dataset - mapped, mapped - dataset


def load_condition_map(path: Path = DEFAULT_CONDITIONS_PATH) -> ConditionMap:
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return ConditionMap.model_validate(raw)
