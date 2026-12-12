"""Find and rank facilities for a triage result (ADR 0009).

Rules:
1. **Never block, never raise.** Providers are tried in order within one time budget; if none
   answers, the result says so and the caller still shows the emergency numbers.
2. **EMERGENCY:** the emergency numbers come first (``call_first``). Then facilities with a
   confirmed emergency department, nearest first; then hospitals whose emergency department is
   not confirmed, clearly labelled. Facilities tagged ``emergency=no`` are never listed.
3. **URGENT / ROUTINE:** facilities tagged with the recommended specialist first, then
   hospitals (which may have that department: "call ahead"), then general practices. For
   URGENT, places open now or within 24 hours come before places that are not.
4. **Honest hours:** open, closed or unknown, never assumed. Distances are straight-line.
5. **Privacy:** providers see a coarsened area (``geo.search_area``); the exact location is
   used here, in memory, for distances, and is not logged or stored.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from enum import StrEnum

from triage.domain import Specialist, Urgency
from triage.facilities.geo import DEFAULT_GRID_DEGREES, haversine_km, search_area
from triage.facilities.hours import HoursStatus, OpenState, hours_status
from triage.facilities.model import Coordinates, Emergency, Facility, FacilityKind
from triage.facilities.providers.base import FacilityProvider, ProviderError, ProviderInfo
from triage.locale import Contact, LocaleConfig
from triage.redflags.rules import Action


class GroupKind(StrEnum):
    EMERGENCY_DEPARTMENT = "emergency_department"
    HOSPITAL_ED_UNCONFIRMED = "hospital_ed_unconfirmed"
    SPECIALIST = "specialist"
    HOSPITAL = "hospital"
    GENERAL = "general"


GROUP_NOTES: dict[GroupKind, str] = {
    GroupKind.EMERGENCY_DEPARTMENT: "Listed in the map data as having an emergency department.",
    GroupKind.HOSPITAL_ED_UNCONFIRMED: (
        "Hospitals whose emergency department is not confirmed in the map data. "
        "Call the emergency number first if you can."
    ),
    GroupKind.SPECIALIST: "Tagged with this specialty in the map data, or its name suggests it.",
    GroupKind.HOSPITAL: "May have this department. Call ahead to check.",
    GroupKind.GENERAL: "General practices and clinics without a listed specialty.",
}


class SearchStatus(StrEnum):
    OK = "ok"
    NOTHING_FOUND = "nothing_found"
    UNAVAILABLE = "unavailable"  # no provider answered in time
    NO_LOCATION = "no_location"  # the user did not share a location


@dataclass(frozen=True)
class RankedFacility:
    facility: Facility
    distance_km: float
    hours: HoursStatus


@dataclass(frozen=True)
class FacilityGroup:
    kind: GroupKind
    note: str
    items: tuple[RankedFacility, ...]


@dataclass(frozen=True)
class FacilitySearchResult:
    status: SearchStatus
    urgency: Urgency
    specialist: Specialist
    call_first: tuple[Contact, ...]
    groups: tuple[FacilityGroup, ...] = ()
    radius_km: float | None = None
    provider: ProviderInfo | None = None
    provider_errors: tuple[str, ...] = ()
    seconds: float = 0.0

    @property
    def facilities(self) -> list[RankedFacility]:
        return [item for group in self.groups for item in group.items]


@dataclass(frozen=True)
class FinderSettings:
    radius_km: float = 10.0
    fallback_radius_km: float = 25.0  # second, wider search if the first finds nothing
    per_group: int = 5
    timeout_seconds: float = 8.0  # whole search, all providers
    grid_degrees: float = DEFAULT_GRID_DEGREES


@dataclass
class FacilityFinder:
    providers: Sequence[FacilityProvider]
    settings: FinderSettings = field(default_factory=FinderSettings)
    clock: Callable[[], datetime] = field(default=lambda: datetime.now(UTC))

    def find(
        self,
        location: Coordinates | None,
        specialist: Specialist,
        urgency: Urgency,
        locale: LocaleConfig | None = None,
    ) -> FacilitySearchResult:
        started = time.monotonic()
        call_first = _call_first(locale, urgency)
        base = FacilitySearchResult(
            status=SearchStatus.NO_LOCATION,
            urgency=urgency,
            specialist=specialist,
            call_first=call_first,
        )
        if location is None:
            return base
        deadline = started + self.settings.timeout_seconds
        errors: list[str] = []
        for radius in (self.settings.radius_km, self.settings.fallback_radius_km):
            found, provider = self._search(location, radius, deadline, errors)
            if provider is None:
                break  # no provider answered; a wider search would not help
            groups = rank(
                found, location, specialist, urgency, self.clock(), radius, self.settings.per_group
            )
            if groups or radius >= self.settings.fallback_radius_km:
                return replace(
                    base,
                    status=SearchStatus.OK if groups else SearchStatus.NOTHING_FOUND,
                    groups=groups,
                    radius_km=radius,
                    provider=provider.info,
                    provider_errors=tuple(errors),
                    seconds=time.monotonic() - started,
                )
        return replace(
            base,
            status=SearchStatus.UNAVAILABLE,
            provider_errors=tuple(errors),
            seconds=time.monotonic() - started,
        )

    def _search(
        self, location: Coordinates, radius_km: float, deadline: float, errors: list[str]
    ) -> tuple[list[Facility], FacilityProvider | None]:
        area = search_area(location, radius_km, self.settings.grid_degrees)
        for provider in self.providers:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                errors.append("time budget used up")
                break
            try:
                return provider.search(area, timeout=remaining), provider
            except ProviderError as error:
                errors.append(f"{provider.info.name}: {error}")
            except Exception as error:  # a provider bug must not break the triage result
                errors.append(f"{provider.info.name}: {type(error).__name__}")
        return [], None


def _call_first(locale: LocaleConfig | None, urgency: Urgency) -> tuple[Contact, ...]:
    if locale is None:
        return ()
    if urgency is Urgency.EMERGENCY:
        return locale.contacts_for(Action.EMERGENCY_CARE)
    return ()


_AVAILABILITY = {OpenState.OPEN: 0, OpenState.UNKNOWN: 1, OpenState.CLOSED: 2}


def rank(
    facilities: Sequence[Facility],
    location: Coordinates,
    specialist: Specialist,
    urgency: Urgency,
    now: datetime,
    radius_km: float,
    per_group: int,
) -> tuple[FacilityGroup, ...]:
    """Group and order facilities. Pure function: the unit tests pin the policy here."""
    ranked = [
        RankedFacility(f, d, hours_status(f, now))
        for f in facilities
        if (d := haversine_km(location, f.location)) <= radius_km
    ]
    by_distance = sorted(ranked, key=lambda r: (r.distance_km, r.facility.id))
    groups: list[tuple[GroupKind, list[RankedFacility]]] = []
    if urgency is Urgency.EMERGENCY:
        confirmed = [r for r in by_distance if r.facility.emergency is Emergency.YES]
        unconfirmed = [
            r
            for r in by_distance
            if r.facility.kind is FacilityKind.HOSPITAL
            and r.facility.emergency is Emergency.UNKNOWN
        ]
        groups = [
            (GroupKind.EMERGENCY_DEPARTMENT, confirmed),
            (GroupKind.HOSPITAL_ED_UNCONFIRMED, unconfirmed),
        ]
    else:

        def is_general(r: RankedFacility) -> bool:
            f = r.facility
            if specialist is not Specialist.GENERAL_PHYSICIAN and (
                Specialist.GENERAL_PHYSICIAN in f.specialities
            ):
                return True
            return (
                not f.specialities
                and not f.other_speciality
                and f.kind is not FacilityKind.HOSPITAL
            )

        matches = [r for r in by_distance if specialist in r.facility.specialities]
        taken = {r.facility.id for r in matches}
        hospitals = [
            r
            for r in by_distance
            if r.facility.kind is FacilityKind.HOSPITAL and r.facility.id not in taken
        ]
        taken |= {r.facility.id for r in hospitals}
        general = [r for r in by_distance if r.facility.id not in taken and is_general(r)]
        groups = [
            (GroupKind.SPECIALIST, matches),
            (GroupKind.HOSPITAL, hospitals),
            (GroupKind.GENERAL, general),
        ]
        if urgency is Urgency.URGENT:
            groups = [(kind, _urgent_order(items, now)) for kind, items in groups]
    return tuple(
        FacilityGroup(kind, GROUP_NOTES[kind], tuple(items[:per_group]))
        for kind, items in groups
        if items
    )


def _urgent_order(items: list[RankedFacility], now: datetime) -> list[RankedFacility]:
    """Open now, then unknown, then closed but opening within 24 h, then the rest."""
    horizon = now + timedelta(hours=24)

    def key(r: RankedFacility) -> tuple[int, float]:
        state = _AVAILABILITY[r.hours.state]
        if r.hours.state is OpenState.CLOSED and (
            r.hours.next_change is None or r.hours.next_change > horizon
        ):
            state = 3
        return state, r.distance_km

    return sorted(items, key=key)
