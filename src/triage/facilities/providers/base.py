"""Provider interface."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from triage.facilities.geo import SearchArea
from triage.facilities.model import Facility


class ProviderError(Exception):
    """A provider could not answer. Messages never contain the search area or user data."""


@dataclass(frozen=True)
class ProviderInfo:
    name: str
    # Who learns the (coarsened) search area: None for a local provider.
    receives_location: str | None
    attribution: str
    licence: str


class FacilityProvider(Protocol):
    @property
    def info(self) -> ProviderInfo: ...

    def search(self, area: SearchArea, *, timeout: float) -> list[Facility]: ...
