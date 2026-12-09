"""Locale data: emergency, crisis and non-emergency phone numbers.

Numbers are data, not code (``knowledge/locales/*.yaml``), each with a verification status, so
that a reviewer can check them without reading Python.
"""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from pathlib import Path
from typing import Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from triage.paths import KNOWLEDGE_DIR
from triage.redflags.rules import Action

LOCALES_DIR: Path = KNOWLEDGE_DIR / "locales"


class NumberVerification(StrEnum):
    CONFIRMED = "confirmed"
    UNVERIFIED = "unverified"


class Contact(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    label: str = Field(min_length=3)
    number: str = Field(pattern=r"^\+?[0-9][0-9 \-]{1,20}$")
    hours: str = "24/7"
    note: str = ""
    verification: NumberVerification
    checked_on: date | None = None
    source: str | None = None

    @model_validator(mode="after")
    def _confirmed_needs_evidence(self) -> Self:
        if self.verification is NumberVerification.CONFIRMED and (
            self.checked_on is None or not self.source
        ):
            raise ValueError(f"{self.label}: confirmed numbers need 'checked_on' and 'source'")
        return self


class LocaleConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    code: str = Field(pattern=r"^[A-Z]{2}$")
    country: str
    emergency: tuple[Contact, ...] = Field(min_length=1)
    crisis: tuple[Contact, ...] = Field(min_length=1)
    non_emergency: tuple[Contact, ...] = ()

    def contacts_for(self, action: Action) -> tuple[Contact, ...]:
        """Numbers to show for a red-flag action, most important first."""
        if action is Action.CRISIS_SUPPORT:
            return self.crisis + self.emergency
        if action is Action.URGENT_CARE:
            return self.non_emergency + self.emergency
        return self.emergency


def load_locale(code: str, directory: Path = LOCALES_DIR) -> LocaleConfig:
    path = directory / f"{code.lower()}.yaml"
    with path.open(encoding="utf-8") as handle:
        config = LocaleConfig.model_validate(yaml.safe_load(handle))
    if config.code != code.upper():
        raise ValueError(f"{path.name}: code {config.code!r} does not match file name")
    return config
