"""Optional provider: Google Places API (New), "Nearby Search".

Off by default. It needs an API key in an environment variable, read at call time, and the UI
must disclose that Google receives the approximate search area. Google reports whether a
place is open now; it does not report medical specialities, so only name keywords can suggest
one. Results are used for one request and not stored, as Google's terms require.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Any

import httpx

from triage.facilities.geo import SearchArea
from triage.facilities.model import Coordinates, Facility, FacilityKind, SpecialitySource
from triage.facilities.providers.base import ProviderError, ProviderInfo
from triage.facilities.specialities import FacilityKnowledge, default_knowledge

ENDPOINT = "https://places.googleapis.com/v1/places:searchNearby"
FIELD_MASK = ",".join(
    [
        "places.id",
        "places.displayName",
        "places.location",
        "places.types",
        "places.primaryType",
        "places.businessStatus",
        "places.currentOpeningHours.openNow",
        "places.nationalPhoneNumber",
        "places.formattedAddress",
        "places.websiteUri",
    ]
)
ATTRIBUTION = "Data from Google"
# Long-standing "Table A" types; an unknown type makes the whole request fail with HTTP 400.
INCLUDED_TYPES = ("doctor", "hospital")
MAX_RADIUS_M = 50_000
_KIND = {
    "hospital": FacilityKind.HOSPITAL,
    "general_hospital": FacilityKind.HOSPITAL,
    "medical_clinic": FacilityKind.CLINIC,
    "doctor": FacilityKind.DOCTOR,
}
_EXCLUDED_TYPES = {
    "dental_clinic",
    "dentist",
    "pharmacy",
    "drugstore",
    "physiotherapist",
    "medical_lab",
    "veterinary_care",
    "chiropractor",
}


class GooglePlacesProvider:
    def __init__(
        self,
        api_key_env: str = "GOOGLE_PLACES_API_KEY",
        *,
        transport: httpx.BaseTransport | None = None,
        knowledge: FacilityKnowledge | None = None,
    ) -> None:
        self.api_key_env = api_key_env
        self.transport = transport
        self.knowledge = knowledge

    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo(
            name="google-places",
            receives_location="Google (approximate area only)",
            attribution=ATTRIBUTION,
            licence="Google Maps Platform Terms of Service (no storage)",
        )

    def search(self, area: SearchArea, *, timeout: float) -> list[Facility]:
        key = os.environ.get(self.api_key_env)
        if not key:
            raise ProviderError(f"Google Places is not configured (set {self.api_key_env})")
        body = {
            "includedTypes": list(INCLUDED_TYPES),
            "maxResultCount": 20,
            "rankPreference": "DISTANCE",
            "locationRestriction": {
                "circle": {
                    "center": {"latitude": area.center.lat, "longitude": area.center.lon},
                    "radius": float(min(area.radius_m, MAX_RADIUS_M)),
                }
            },
        }
        headers = {"X-Goog-Api-Key": key, "X-Goog-FieldMask": FIELD_MASK}
        try:
            with httpx.Client(transport=self.transport) as client:
                response = client.post(ENDPOINT, json=body, headers=headers, timeout=timeout)
        except httpx.HTTPError as error:
            raise ProviderError(f"Google Places unreachable: {type(error).__name__}") from None
        if response.status_code != 200:
            raise ProviderError(f"Google Places returned HTTP {response.status_code}")
        try:
            places = response.json().get("places", [])
        except ValueError:
            raise ProviderError("Google Places returned invalid JSON") from None
        knowledge = self.knowledge or default_knowledge()
        return [f for p in places if (f := _parse(p, knowledge)) is not None]


def _parse(place: Mapping[str, Any], knowledge: FacilityKnowledge) -> Facility | None:
    types = set(place.get("types") or [])
    if types & _EXCLUDED_TYPES or place.get("businessStatus") not in (None, "OPERATIONAL"):
        return None
    kind = next((k for t, k in _KIND.items() if place.get("primaryType") == t), None) or next(
        (k for t, k in _KIND.items() if t in types), None
    )
    location = place.get("location") or {}
    if kind is None or "latitude" not in location or "longitude" not in location:
        return None
    name = (place.get("displayName") or {}).get("text")
    if knowledge.name_is_excluded(name, is_hospital=kind is FacilityKind.HOSPITAL):
        return None
    specialities = knowledge.from_name(name)
    open_now = (place.get("currentOpeningHours") or {}).get("openNow")
    return Facility(
        id=f"google:{place.get('id')}",
        name=name,
        kind=kind,
        location=Coordinates(lat=location["latitude"], lon=location["longitude"]),
        specialities=specialities,
        speciality_source=SpecialitySource.NAME if specialities else None,
        open_now=open_now if isinstance(open_now, bool) else None,
        phone=place.get("nationalPhoneNumber"),
        website=place.get("websiteUri"),
        address=place.get("formattedAddress"),
        source="google",
        attribution=ATTRIBUTION,
    )
