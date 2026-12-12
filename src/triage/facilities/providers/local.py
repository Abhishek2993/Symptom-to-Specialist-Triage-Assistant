"""Offline provider: search a facility extract on disk (JSON Lines of ``Facility``).

Nothing leaves the machine. Extracts are built from open data in advance, e.g. Overture Maps
places (``triage.facilities.overture``) for a region.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from triage.facilities.geo import SearchArea, haversine_many_km
from triage.facilities.model import Facility
from triage.facilities.providers.base import ProviderError, ProviderInfo


class LocalExtractProvider:
    def __init__(self, path: Path, *, attribution: str, licence: str) -> None:
        self.path = path
        self._attribution, self._licence = attribution, licence
        self._facilities: list[Facility] | None = None
        self._lats = np.zeros(0)
        self._lons = np.zeros(0)

    @classmethod
    def from_facilities(
        cls, facilities: list[Facility], *, attribution: str, licence: str
    ) -> LocalExtractProvider:
        provider = cls(Path("<memory>"), attribution=attribution, licence=licence)
        provider._index(facilities)
        return provider

    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo(
            name=f"local-extract:{self.path.name}",
            receives_location=None,
            attribution=self._attribution,
            licence=self._licence,
        )

    def _index(self, facilities: list[Facility]) -> None:
        self._facilities = facilities
        self._lats = np.array([f.location.lat for f in facilities], dtype=np.float64)
        self._lons = np.array([f.location.lon for f in facilities], dtype=np.float64)

    def _load(self) -> list[Facility]:
        if self._facilities is None:
            if not self.path.exists():
                raise ProviderError(f"facility extract not found: {self.path.name}")
            with self.path.open(encoding="utf-8") as handle:
                rows = [json.loads(line) for line in handle if line.strip()]
            self._index([Facility.model_validate(row) for row in rows])
        if self._facilities is None:  # pragma: no cover - _index always sets it
            raise ProviderError("facility extract could not be loaded")
        return self._facilities

    def search(self, area: SearchArea, *, timeout: float) -> list[Facility]:
        facilities = self._load()
        if not facilities:
            return []
        distance = haversine_many_km(area.center, self._lats, self._lons)
        return [facilities[i] for i in np.flatnonzero(distance <= area.radius_km)]


def write_extract(facilities: list[Facility], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("w", encoding="utf-8") as handle:
        for facility in sorted(facilities, key=lambda f: f.id):
            handle.write(facility.model_dump_json(exclude_none=True) + "\n")
    tmp.replace(path)
