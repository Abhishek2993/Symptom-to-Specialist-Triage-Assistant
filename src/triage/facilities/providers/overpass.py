"""OpenStreetMap via the Overpass API (default provider).

The query is generic: every hospital, clinic and doctor around a grid point (about 1 km cells).
Specialist filtering and exact distances happen locally, so the server learns an approximate
area and nothing about the user's condition. Several public Overpass instances are tried in
order; a timeout, rate limit or server error moves on to the next.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import httpx

from triage.facilities.geo import SearchArea
from triage.facilities.model import Coordinates, Emergency, Facility, FacilityKind, SpecialitySource
from triage.facilities.providers.base import ProviderError, ProviderInfo
from triage.facilities.specialities import FacilityKnowledge, default_knowledge

DEFAULT_ENDPOINTS: tuple[str, ...] = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
)
USER_AGENT = "triage-assistant/0.1 (research prototype; facility search)"
ATTRIBUTION = "© OpenStreetMap contributors"
LICENCE = "ODbL-1.0"
_RETRY_STATUS = {429, 500, 502, 503, 504}

_KINDS: Mapping[str, FacilityKind] = {
    "hospital": FacilityKind.HOSPITAL,
    "clinic": FacilityKind.CLINIC,
    "centre": FacilityKind.CLINIC,
    "doctors": FacilityKind.DOCTOR,
    "doctor": FacilityKind.DOCTOR,
}


def build_query(area: SearchArea, timeout_s: int = 25) -> str:
    lat, lon, r = f"{area.center.lat:.6f}", f"{area.center.lon:.6f}", area.radius_m
    around = f"(around:{r},{lat},{lon})"
    return (
        f"[out:json][timeout:{timeout_s}];\n"
        "(\n"
        f'  nwr["amenity"~"^(hospital|clinic|doctors)$"]{around};\n'
        f'  nwr["healthcare"~"^(hospital|clinic|doctor|centre)$"]{around};\n'
        ");\n"
        "out center tags;"
    )


def parse_elements(
    elements: Iterable[Mapping[str, Any]], knowledge: FacilityKnowledge | None = None
) -> list[Facility]:
    knowledge = knowledge or default_knowledge()
    out: dict[str, Facility] = {}
    for element in elements:
        facility = _parse_one(element, knowledge)
        if facility is not None:
            out.setdefault(facility.id, facility)
    return list(out.values())


def _parse_one(element: Mapping[str, Any], knowledge: FacilityKnowledge) -> Facility | None:
    tags: Mapping[str, str] = element.get("tags") or {}
    kind = _KINDS.get(tags.get("healthcare", "")) or _KINDS.get(tags.get("amenity", ""))
    if kind is None:
        return None
    if element.get("type") == "node":
        lat, lon = element.get("lat"), element.get("lon")
    else:
        center = element.get("center") or {}
        lat, lon = center.get("lat"), center.get("lon")
    if lat is None or lon is None:
        return None
    name = tags.get("name:en") or tags.get("name")
    specialities, excluded = knowledge.from_osm(tags.get("healthcare:speciality"))
    if excluded or knowledge.name_is_excluded(name, is_hospital=kind is FacilityKind.HOSPITAL):
        return None
    source = SpecialitySource.TAG if specialities else None
    if not specialities:
        specialities = knowledge.from_name(name)
        source = SpecialitySource.NAME if specialities else None
    emergency = {"yes": Emergency.YES, "no": Emergency.NO}.get(
        tags.get("emergency", "").lower(), Emergency.UNKNOWN
    )
    return Facility(
        id=f"osm:{element.get('type', 'node')}/{element.get('id')}",
        name=name,
        kind=kind,
        location=Coordinates(lat=float(lat), lon=float(lon)),
        specialities=specialities,
        speciality_source=source,
        other_speciality=knowledge.osm_other_speciality(tags.get("healthcare:speciality")),
        emergency=emergency,
        opening_hours=tags.get("opening_hours"),
        phone=tags.get("contact:phone") or tags.get("phone"),
        website=tags.get("contact:website") or tags.get("website"),
        address=_address(tags),
        source="openstreetmap",
        attribution=ATTRIBUTION,
    )


def _address(tags: Mapping[str, str]) -> str | None:
    if tags.get("addr:full"):
        return tags["addr:full"]
    street = " ".join(p for p in (tags.get("addr:housenumber"), tags.get("addr:street")) if p)
    parts = [street, tags.get("addr:city"), tags.get("addr:postcode")]
    text = ", ".join(p for p in parts if p)
    return text or None


class OverpassProvider:
    def __init__(
        self,
        endpoints: Sequence[str] = DEFAULT_ENDPOINTS,
        *,
        transport: httpx.BaseTransport | None = None,
        knowledge: FacilityKnowledge | None = None,
    ) -> None:
        if not endpoints:
            raise ValueError("at least one Overpass endpoint is required")
        self.endpoints = tuple(endpoints)
        self.transport = transport
        self.knowledge = knowledge
        self.last_endpoint: str | None = None

    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo(
            name="openstreetmap-overpass",
            receives_location="the public Overpass API server (approximate area only)",
            attribution=ATTRIBUTION,
            licence=LICENCE,
        )

    def search(self, area: SearchArea, *, timeout: float) -> list[Facility]:
        deadline = time.monotonic() + timeout
        failures: list[str] = []
        with httpx.Client(
            transport=self.transport, headers={"User-Agent": USER_AGENT}, follow_redirects=True
        ) as client:
            for endpoint in self.endpoints:
                remaining = deadline - time.monotonic()
                if remaining <= 0.5:
                    failures.append("deadline reached")
                    break
                query = build_query(area, timeout_s=max(1, int(remaining)))
                try:
                    response = client.post(endpoint, data={"data": query}, timeout=remaining)
                except httpx.HTTPError as error:
                    failures.append(type(error).__name__)
                    continue
                if response.status_code in _RETRY_STATUS:
                    failures.append(f"HTTP {response.status_code}")
                    continue
                if response.status_code != 200:
                    raise ProviderError(f"Overpass returned HTTP {response.status_code}")
                try:
                    payload = response.json()
                except ValueError:
                    failures.append("invalid JSON")
                    continue
                elements = payload.get("elements", [])
                if not elements and "runtime error" in str(payload.get("remark", "")):
                    failures.append("server-side timeout")  # Overpass reports these with 200
                    continue
                self.last_endpoint = endpoint
                return parse_elements(elements, self.knowledge)
        raise ProviderError("no Overpass endpoint answered: " + "; ".join(failures))
