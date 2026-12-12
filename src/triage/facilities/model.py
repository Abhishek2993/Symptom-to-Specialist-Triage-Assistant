"""Provider-independent facility records."""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from triage.domain import Specialist


class Coordinates(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    lat: float = Field(ge=-90.0, le=90.0)
    lon: float = Field(ge=-180.0, le=180.0)


class FacilityKind(StrEnum):
    HOSPITAL = "hospital"
    URGENT_CARE = "urgent_care"  # urgent care / walk-in; not confirmed as an emergency department
    CLINIC = "clinic"
    DOCTOR = "doctor"


class Emergency(StrEnum):
    """Does the facility have an emergency department? ``unknown`` is the honest default."""

    YES = "yes"
    NO = "no"
    UNKNOWN = "unknown"


class SpecialitySource(StrEnum):
    TAG = "tag"  # explicit tag or category from the data source
    NAME = "name"  # whole-word keyword in the facility's name (weaker; shown as such)


class Facility(BaseModel):
    """One facility as any provider reports it. Stored only in public-data extracts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=3)  # "<source>:<source id>", e.g. "osm:way/123"
    name: str | None = None
    kind: FacilityKind
    location: Coordinates
    specialities: tuple[Specialist, ...] = ()
    speciality_source: SpecialitySource | None = None
    # The source lists a specialty the app does not recommend (e.g. dermatology): such a
    # facility is never offered as a general practice.
    other_speciality: bool = False
    emergency: Emergency = Emergency.UNKNOWN
    opening_hours: str | None = None  # OpenStreetMap opening_hours syntax, as published
    open_now: bool | None = None  # only providers that compute it themselves (Google)
    phone: str | None = None
    website: str | None = None
    address: str | None = None
    source: str  # "openstreetmap" | "overture" | "google"
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)  # source's existence score
    attribution: str
