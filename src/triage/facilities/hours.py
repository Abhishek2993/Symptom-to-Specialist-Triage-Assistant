"""Is a facility open now? Three answers: open, closed, or unknown, never a guess.

``opening_hours`` strings use OpenStreetMap's syntax, parsed by ``opening-hours-py`` (MIT OR
Apache-2.0), which resolves the local time zone, public holidays and sunrise/sunset from the
facility's coordinates. Anything it cannot parse, a missing value, or an explicit "unknown"
rule all give UNKNOWN: the app then says "hours not listed - call before going".
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from zoneinfo import ZoneInfo

import opening_hours

from triage.facilities.model import Facility

_UTC = ZoneInfo("UTC")


class OpenState(StrEnum):
    OPEN = "open"
    CLOSED = "closed"
    UNKNOWN = "unknown"


class HoursReason(StrEnum):
    PARSED = "parsed"
    PROVIDER = "provider"  # the provider computed it (Google's openNow)
    NOT_LISTED = "not_listed"
    UNPARSEABLE = "unparseable"
    UNKNOWN_RULE = "unknown_rule"  # the expression itself says "unknown" for this time


@dataclass(frozen=True)
class HoursStatus:
    state: OpenState
    reason: HoursReason
    always_open: bool = False
    next_change: datetime | None = None  # when the state changes, if known and within a year
    # The expression has public-holiday rules but the parser has no holiday calendar for this
    # place (true for India in opening-hours-py 2.1): the answer may be wrong on a holiday.
    holiday_caveat: bool = False


def hours_status(facility: Facility, at: datetime) -> HoursStatus:
    if at.tzinfo is None:
        raise ValueError("'at' must be timezone-aware")
    raw = (facility.opening_hours or "").strip()
    if raw:
        return parse_status(raw, at, (facility.location.lat, facility.location.lon))
    if facility.open_now is not None:
        state = OpenState.OPEN if facility.open_now else OpenState.CLOSED
        return HoursStatus(state, HoursReason.PROVIDER)
    return HoursStatus(OpenState.UNKNOWN, HoursReason.NOT_LISTED)


def parse_status(raw: str, at: datetime, coords: tuple[float, float]) -> HoursStatus:
    # The parser needs a zoneinfo-based time; it converts to the facility's own time zone,
    # which it infers from the coordinates.
    at = at.astimezone(_UTC)
    try:
        expression = opening_hours.OpeningHours(raw, coords=coords, max_interval_days=366)
        state, _comment = expression.state(at)
        change = expression.next_change(at)
    except (opening_hours.ParserError, opening_hours.InvalidCoordinatesError, SyntaxError):
        return HoursStatus(OpenState.UNKNOWN, HoursReason.UNPARSEABLE)
    except (
        ValueError,
        TypeError,
        OverflowError,
        RuntimeError,
    ):  # defensive: never let hours break search
        return HoursStatus(OpenState.UNKNOWN, HoursReason.UNPARSEABLE)
    if state == opening_hours.State.UNKNOWN:
        return HoursStatus(OpenState.UNKNOWN, HoursReason.UNKNOWN_RULE, next_change=change)
    is_open = state == opening_hours.State.OPEN
    return HoursStatus(
        OpenState.OPEN if is_open else OpenState.CLOSED,
        HoursReason.PARSED,
        always_open=is_open and change is None,
        next_change=change,
        holiday_caveat=_HOLIDAY.search(raw) is not None and not _has_holiday_calendar(coords, at),
    )


_HOLIDAY = re.compile(r"\b(PH|SH)\b")


def _has_holiday_calendar(coords: tuple[float, float], at: datetime) -> bool:
    """Does the parser know any public holiday for this place in the coming year?"""
    try:
        probe = opening_hours.OpeningHours("PH", coords=coords, max_interval_days=366)
        return probe.next_change(at) is not None
    except (opening_hours.ParserError, ValueError, TypeError, RuntimeError):
        return False
