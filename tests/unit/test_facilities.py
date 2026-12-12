"""Phase 6: facility finder. All network calls use fake transports; fixtures are synthetic."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from triage.domain import Specialist, Urgency
from triage.facilities.finder import (
    FacilityFinder,
    FinderSettings,
    GroupKind,
    SearchStatus,
    rank,
)
from triage.facilities.geo import coarsen, haversine_km, search_area
from triage.facilities.hours import HoursReason, OpenState, hours_status, parse_status
from triage.facilities.model import (
    Coordinates,
    Emergency,
    Facility,
    FacilityKind,
    SpecialitySource,
)
from triage.facilities.overture import overlapping_row_groups, to_facility
from triage.facilities.providers.base import ProviderError, ProviderInfo
from triage.facilities.providers.google_places import GooglePlacesProvider
from triage.facilities.providers.local import LocalExtractProvider, write_extract
from triage.facilities.providers.overpass import OverpassProvider, build_query, parse_elements
from triage.facilities.specialities import default_knowledge
from triage.locale import load_locale

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "facilities"
IST = ZoneInfo("Asia/Kolkata")
DELHI = Coordinates(lat=28.6139, lon=77.2090)
MONDAY_11 = datetime(2026, 12, 14, 11, 0, tzinfo=IST)


def facility(
    fid: str,
    *,
    km_north: float = 1.0,
    kind: FacilityKind = FacilityKind.CLINIC,
    specialities: tuple[Specialist, ...] = (),
    emergency: Emergency = Emergency.UNKNOWN,
    hours: str | None = None,
    open_now: bool | None = None,
) -> Facility:
    return Facility(
        id=f"test:{fid}",
        name=fid,
        kind=kind,
        location=Coordinates(lat=DELHI.lat + km_north / 111.2, lon=DELHI.lon),
        specialities=specialities,
        speciality_source=SpecialitySource.TAG if specialities else None,
        emergency=emergency,
        opening_hours=hours,
        open_now=open_now,
        source="test",
        attribution="test",
    )


# ------------------------------------------------------------------------------- geo


def test_haversine_known_distance() -> None:
    # Delhi (Connaught Place) to Mumbai (CST): about 1,150 km great-circle.
    assert haversine_km(DELHI, Coordinates(lat=18.9398, lon=72.8355)) == pytest.approx(1150, abs=15)
    assert haversine_km(DELHI, DELHI) == 0.0


def test_coarsen_hides_position_within_a_cell() -> None:
    a = coarsen(Coordinates(lat=28.61391, lon=77.20902))
    b = coarsen(Coordinates(lat=28.61449, lon=77.21449))
    assert a == b == Coordinates(lat=28.61, lon=77.21)


@settings(max_examples=200, deadline=None)
@given(
    lat=st.floats(min_value=-70, max_value=70),
    lon=st.floats(min_value=-179, max_value=179),
    radius=st.floats(min_value=0.5, max_value=30),
    bearing_lat=st.floats(min_value=-1, max_value=1),
    bearing_lon=st.floats(min_value=-1, max_value=1),
)
def test_search_area_never_misses_a_facility_within_radius(
    lat: float, lon: float, radius: float, bearing_lat: float, bearing_lon: float
) -> None:
    """Coarsening must not lose results: the widened circle contains the true circle."""
    user = Coordinates(lat=lat, lon=lon)
    area = search_area(user, radius)
    norm = max(1e-9, (bearing_lat**2 + bearing_lon**2) ** 0.5)
    step = radius / 111.2 * 0.999
    candidate = Coordinates(
        lat=max(-90, min(90, lat + step * bearing_lat / norm)),
        lon=lon + step * bearing_lon / norm,
    )
    if haversine_km(user, candidate) <= radius:
        assert haversine_km(area.center, candidate) <= area.radius_km + 1e-6


def test_search_area_rejects_bad_radius() -> None:
    with pytest.raises(ValueError):
        search_area(DELHI, 0)


# ----------------------------------------------------------------------------- hours


@pytest.mark.parametrize(
    ("raw", "at", "state", "reason"),
    [
        ("24/7", MONDAY_11, OpenState.OPEN, HoursReason.PARSED),
        ("Mo-Sa 09:00-21:00; Su off", MONDAY_11, OpenState.OPEN, HoursReason.PARSED),
        (
            "Mo-Sa 09:00-21:00; Su off",
            MONDAY_11 - timedelta(days=1),
            OpenState.CLOSED,
            HoursReason.PARSED,
        ),
        (
            "Mo-Sa 09:00-21:00",
            datetime(2026, 12, 14, 3, 30, tzinfo=UTC),
            OpenState.OPEN,
            HoursReason.PARSED,
        ),
        (
            "Mo-Sa 09:00-21:00",
            datetime(2026, 12, 14, 3, 29, tzinfo=UTC),
            OpenState.CLOSED,
            HoursReason.PARSED,
        ),
        (
            "Mo-Su 18:00-02:00",
            datetime(2026, 12, 15, 1, 0, tzinfo=IST),
            OpenState.OPEN,
            HoursReason.PARSED,
        ),
        (
            "Mo-Fr 10:00-18:00 || unknown",
            MONDAY_11 - timedelta(days=1),
            OpenState.UNKNOWN,
            HoursReason.UNKNOWN_RULE,
        ),
        ("10am to 6pm", MONDAY_11, OpenState.UNKNOWN, HoursReason.UNPARSEABLE),
        ("Mo-Fr 9-5", MONDAY_11, OpenState.UNKNOWN, HoursReason.UNPARSEABLE),
    ],
)
def test_parse_status(raw: str, at: datetime, state: OpenState, reason: HoursReason) -> None:
    status = parse_status(raw, at, (DELHI.lat, DELHI.lon))
    assert (status.state, status.reason) == (state, reason)


def test_always_open_and_next_change() -> None:
    assert parse_status("24/7", MONDAY_11, (DELHI.lat, DELHI.lon)).always_open
    status = parse_status("Mo-Sa 09:00-21:00", MONDAY_11, (DELHI.lat, DELHI.lon))
    assert not status.always_open
    assert status.next_change == datetime(2026, 12, 14, 21, 0, tzinfo=IST)


def test_holiday_caveat_only_where_the_parser_has_no_calendar() -> None:
    raw = "Mo-Su 10:00-18:00; PH off"
    assert parse_status(raw, MONDAY_11, (DELHI.lat, DELHI.lon)).holiday_caveat  # India
    assert not parse_status(raw, MONDAY_11, (52.52, 13.40)).holiday_caveat  # Germany
    assert not parse_status("Mo-Su 10:00-18:00", MONDAY_11, (DELHI.lat, DELHI.lon)).holiday_caveat


def test_hours_status_sources() -> None:
    assert hours_status(facility("a"), MONDAY_11).reason is HoursReason.NOT_LISTED
    assert hours_status(facility("b", open_now=False), MONDAY_11).state is OpenState.CLOSED
    tagged = facility("c", hours="24/7", open_now=False)  # published hours win
    assert hours_status(tagged, MONDAY_11).state is OpenState.OPEN
    with pytest.raises(ValueError, match="timezone"):
        hours_status(facility("d"), datetime(2026, 12, 14, 11, 0))


# ----------------------------------------------------------------------- specialities


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("City Heart Hospital", (Specialist.CARDIOLOGIST,)),
        ("Sacred Heart Hospital", ()),  # a name, not a specialty
        ("Dr Rao ENT Clinic", (Specialist.ENT,)),
        ("Rainbow Children's Hospital", (Specialist.PEDIATRICIAN,)),
        ("Ortho Care Clinic", (Specialist.ORTHOPEDIST,)),
        ("Orthocare", ()),  # whole words only
        ("Gentle Clinic", ()),  # "ent" inside a word does not count
        ("Shankara Cancer Hospital", (Specialist.ONCOLOGIST,)),
        (None, ()),
    ],
)
def test_name_keywords(name: str | None, expected: tuple[Specialist, ...]) -> None:
    assert default_knowledge().from_name(name) == expected


@pytest.mark.parametrize(
    ("name", "is_hospital", "excluded"),
    [
        ("Aarya Ayurveda", False, True),
        ("Smile Dental Care", False, True),
        ("Sunrise Diagnostics", False, True),
        ("Apollo Hospital and Diagnostic Centre", False, False),
        ("Life Pathology Lab", True, False),  # a hospital by category is kept
        ("Ayurvedic Hospital", True, True),  # out of scope even as a hospital
        ("City Clinic", False, False),
    ],
)
def test_name_exclusions(name: str, is_hospital: bool, excluded: bool) -> None:
    assert default_knowledge().name_is_excluded(name, is_hospital=is_hospital) is excluded


def test_osm_specialities() -> None:
    k = default_knowledge()
    assert k.from_osm("cardiology;paediatrics") == (
        (Specialist.CARDIOLOGIST, Specialist.PEDIATRICIAN),
        False,
    )
    assert k.from_osm("ayurveda") == ((), True)
    assert k.from_osm("ayurveda;general") == ((Specialist.GENERAL_PHYSICIAN,), False)
    assert k.from_osm(None) == ((), False)


def test_knowledge_covers_every_recommended_specialist() -> None:
    """Every specialist the condition map can recommend must be findable by tag."""
    from triage.knowledge.conditions import load_condition_map

    k = default_knowledge()
    recommended = {c.primary_specialist for c in load_condition_map().conditions}
    tagged = set(k.osm_speciality.values()) & set(k.overture_category.values())
    assert recommended <= tagged
    assert recommended <= set(k.name_keywords) | {Specialist.EMERGENCY_MEDICINE}


# --------------------------------------------------------------------------- Overpass


def load_overpass_fixture() -> dict[str, Any]:
    data: dict[str, Any] = json.loads((FIXTURES / "overpass_delhi.json").read_text())
    return data


def test_overpass_query_is_generic_and_coarse() -> None:
    area = search_area(Coordinates(lat=28.61391, lon=77.20902), 10)
    query = build_query(area)
    assert "28.610000,77.210000" in query  # grid point, not the user's position
    assert "28.61391" not in query and "77.20902" not in query
    assert "speciality" not in query  # the server does not learn what the user needs
    assert f"around:{area.radius_m}," in query


def test_overpass_parsing() -> None:
    found = {f.id: f for f in parse_elements(load_overpass_fixture()["elements"])}
    aiims = found["osm:way/1001"]
    assert aiims.kind is FacilityKind.HOSPITAL and aiims.emergency is Emergency.YES
    assert aiims.location == Coordinates(lat=28.5672, lon=77.2100)  # way: uses "center"
    assert aiims.name == "All India Institute of Medical Sciences"  # name:en preferred
    heart = found["osm:node/2001"]
    assert heart.specialities == (Specialist.CARDIOLOGIST,)
    assert heart.speciality_source is SpecialitySource.TAG
    assert heart.opening_hours == "Mo-Sa 09:00-20:00"
    ent = found["osm:node/2002"]
    assert ent.specialities == (Specialist.ENT,) and ent.speciality_source is SpecialitySource.NAME
    assert found["osm:node/2004"].emergency is Emergency.NO
    assert "osm:node/2003" not in found  # ayurveda by speciality tag
    assert "osm:node/2005" not in found  # dentist by name
    assert "osm:node/2006" not in found  # pharmacy: not a facility kind we list
    assert "osm:way/1002" not in found  # no coordinates
    assert found["osm:node/2007"].address == "12 Ring Road, New Delhi, 110029"
    assert found["osm:node/2009"].other_speciality and not found["osm:node/2008"].other_speciality


def json_transport(
    responses: Sequence[httpx.Response | Exception], seen: list[httpx.Request]
) -> httpx.MockTransport:
    queue = list(responses)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    return httpx.MockTransport(handler)


def test_overpass_falls_back_to_the_next_endpoint() -> None:
    seen: list[httpx.Request] = []
    transport = json_transport(
        [
            httpx.ConnectTimeout("slow"),
            httpx.Response(429),
            httpx.Response(200, json={"elements": [], "remark": "runtime error: Query timed out"}),
            httpx.Response(200, json=load_overpass_fixture()),
        ],
        seen,
    )
    provider = OverpassProvider(
        ["https://a/i", "https://b/i", "https://c/i", "https://d/i"], transport=transport
    )
    found = provider.search(search_area(DELHI, 5), timeout=10)
    assert len(found) == 7 and provider.last_endpoint == "https://d/i"
    assert [str(r.url) for r in seen] == [
        "https://a/i",
        "https://b/i",
        "https://c/i",
        "https://d/i",
    ]
    assert seen[0].headers["User-Agent"].startswith("triage-assistant/")


def test_overpass_error_names_no_location() -> None:
    seen: list[httpx.Request] = []
    transport = json_transport([httpx.Response(503), httpx.Response(504)], seen)
    provider = OverpassProvider(["https://a/i", "https://b/i"], transport=transport)
    with pytest.raises(ProviderError) as error:
        provider.search(search_area(DELHI, 5), timeout=10)
    assert "28." not in str(error.value) and "77." not in str(error.value)
    with pytest.raises(ProviderError, match="HTTP 400"):
        OverpassProvider(
            ["https://a/i"], transport=json_transport([httpx.Response(400)], [])
        ).search(search_area(DELHI, 5), timeout=10)


# ----------------------------------------------------------------------------- Google


def test_google_requires_a_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TEST_PLACES_KEY", raising=False)
    with pytest.raises(ProviderError, match="not configured"):
        GooglePlacesProvider("TEST_PLACES_KEY").search(search_area(DELHI, 5), timeout=5)


def test_google_parsing_and_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_PLACES_KEY", "dummy-key")
    seen: list[httpx.Request] = []
    payload = json.loads((FIXTURES / "google_places_delhi.json").read_text())
    provider = GooglePlacesProvider(
        "TEST_PLACES_KEY", transport=json_transport([httpx.Response(200, json=payload)], seen)
    )
    found = {f.id: f for f in provider.search(search_area(DELHI, 60), timeout=5)}
    body = json.loads(seen[0].content)
    assert seen[0].headers["X-Goog-Api-Key"] == "dummy-key"
    assert body["locationRestriction"]["circle"]["radius"] == 50_000  # API maximum
    assert body["locationRestriction"]["circle"]["center"] == {
        "latitude": 28.61,
        "longitude": 77.21,
    }
    assert found["google:p1"].kind is FacilityKind.HOSPITAL and found["google:p1"].open_now is True
    assert found["google:p2"].specialities == (Specialist.CARDIOLOGIST,)
    assert found["google:p2"].speciality_source is SpecialitySource.NAME
    assert "google:p3" not in found  # dental clinic
    assert "google:p4" not in found  # permanently closed


def test_google_http_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEST_PLACES_KEY", "dummy-key")
    provider = GooglePlacesProvider(
        "TEST_PLACES_KEY", transport=json_transport([httpx.Response(403)], [])
    )
    with pytest.raises(ProviderError, match="HTTP 403"):
        provider.search(search_area(DELHI, 5), timeout=5)


# ---------------------------------------------------------------------------- Overture


def test_overture_mapping() -> None:
    k = default_knowledge()

    def row(primary: str, hierarchy: list[str], name: str, **extra: Any) -> dict[str, Any]:
        return {
            "id": "x1",
            "names": {"primary": name},
            "taxonomy": {"primary": primary, "hierarchy": hierarchy, "alternates": []},
            "bbox": {"xmin": 77.2, "xmax": 77.2, "ymin": 28.6, "ymax": 28.6},
            "confidence": 0.8,
            "phones": ["+911100000000"],
            **extra,
        }

    ed = to_facility(
        row("emergency_department", ["health_care", "hospital", "emergency_department"], "X"), k
    )
    assert ed is not None and ed.kind is FacilityKind.HOSPITAL and ed.emergency is Emergency.YES
    cardio = to_facility(
        row("cardiology", ["health_care", "doctors_office", "cardiology"], "Dr A"), k
    )
    assert cardio is not None and cardio.kind is FacilityKind.DOCTOR
    assert cardio.specialities == (Specialist.CARDIOLOGIST,) and cardio.confidence == 0.8
    generic = to_facility(row("health_care", ["health_care"], "Shishu Clinic"), k)
    assert generic is not None and generic.speciality_source is SpecialitySource.NAME
    assert to_facility(row("dental_clinic", ["health_care", "dental_clinic"], "Smile"), k) is None
    assert to_facility(row("health_care", ["health_care"], "Aarya Ayurveda"), k) is None
    assert to_facility(row("restaurant", ["food_and_drink", "restaurant"], "Cafe"), k) is None
    # Overture files doctors' offices under the lab category: they must be kept.
    office = to_facility(
        row(
            "doctors_office",
            [
                "health_care",
                "outpatient_care_facility",
                "diagnostics_imaging_or_lab_service",
                "doctors_office",
            ],
            "Dr B",
        ),
        k,
    )
    assert office is not None and office.kind is FacilityKind.DOCTOR and not office.other_speciality
    lab = [
        "health_care",
        "outpatient_care_facility",
        "diagnostics_imaging_or_lab_service",
        "laboratory_testing",
    ]
    assert to_facility(row("laboratory_testing", lab, "Dr Lal Labs"), k) is None
    derm = to_facility(
        row(
            "dermatology",
            ["health_care", "outpatient_care_facility", "specialized_health_care", "dermatology"],
            "Skin",
        ),
        k,
    )
    assert derm is not None and derm.other_speciality and derm.specialities == ()
    closed = row(
        "hospital", ["health_care", "hospital"], "Old", operating_status="permanently_closed"
    )
    assert to_facility(closed, k) is None


def test_row_group_selection_uses_bbox_statistics() -> None:
    import pyarrow as pa  # type: ignore[import-untyped]
    import pyarrow.parquet as pq  # type: ignore[import-untyped]

    rows = [(-10.0, 50.0), (77.2, 28.6), (139.7, 35.7)]
    table = pa.table(
        {
            "bbox": pa.array(
                [{"xmin": x, "xmax": x, "ymin": y, "ymax": y} for x, y in rows],
                type=pa.struct([(k, pa.float64()) for k in ("xmin", "xmax", "ymin", "ymax")]),
            )
        }
    )
    import io

    buffer = io.BytesIO()
    pq.write_table(table, buffer, row_group_size=1)
    metadata = pq.ParquetFile(io.BytesIO(buffer.getvalue())).metadata
    assert overlapping_row_groups(metadata, (76.8, 28.4, 77.4, 28.9)) == [1]
    assert overlapping_row_groups(metadata, (-20, 0, 150, 60)) == [0, 1, 2]


# ---------------------------------------------------------------------- local provider


def test_local_extract_round_trip(tmp_path: Path) -> None:
    items = [facility("near", km_north=2), facility("far", km_north=40)]
    path = tmp_path / "x.jsonl"
    write_extract(items, path)
    provider = LocalExtractProvider(path, attribution="t", licence="t")
    assert provider.info.receives_location is None
    found = provider.search(search_area(DELHI, 10), timeout=1)
    assert [f.id for f in found] == ["test:near"]
    with pytest.raises(ProviderError):
        LocalExtractProvider(tmp_path / "missing.jsonl", attribution="t", licence="t").search(
            search_area(DELHI, 10), timeout=1
        )


# ---------------------------------------------------------------------------- ranking


def ranked_ids(groups: Sequence[Any]) -> dict[GroupKind, list[str]]:
    return {g.kind: [r.facility.id.removeprefix("test:") for r in g.items] for g in groups}


def test_emergency_ranking() -> None:
    items = [
        facility("ed_far", km_north=8, kind=FacilityKind.HOSPITAL, emergency=Emergency.YES),
        facility("hosp_near", km_north=1, kind=FacilityKind.HOSPITAL),
        facility("ed_near", km_north=3, kind=FacilityKind.HOSPITAL, emergency=Emergency.YES),
        facility("no_ed", km_north=0.5, kind=FacilityKind.HOSPITAL, emergency=Emergency.NO),
        facility("clinic", km_north=0.2, specialities=(Specialist.CARDIOLOGIST,)),
        facility("out_of_radius", km_north=30, kind=FacilityKind.HOSPITAL, emergency=Emergency.YES),
    ]
    groups = rank(items, DELHI, Specialist.EMERGENCY_MEDICINE, Urgency.EMERGENCY, MONDAY_11, 10, 5)
    assert [g.kind for g in groups] == [
        GroupKind.EMERGENCY_DEPARTMENT,
        GroupKind.HOSPITAL_ED_UNCONFIRMED,
    ]
    assert ranked_ids(groups) == {
        GroupKind.EMERGENCY_DEPARTMENT: ["ed_near", "ed_far"],
        GroupKind.HOSPITAL_ED_UNCONFIRMED: ["hosp_near"],
    }


def test_specialist_ranking_routine_and_urgent() -> None:
    items = [
        facility(
            "cardio_closed_long",
            km_north=1,
            specialities=(Specialist.CARDIOLOGIST,),
            hours="Tu-Sa 09:00-17:00",
        ),
        facility("cardio_unknown", km_north=2, specialities=(Specialist.CARDIOLOGIST,)),
        facility(
            "cardio_open",
            km_north=3,
            specialities=(Specialist.CARDIOLOGIST,),
            hours="Mo-Fr 09:00-17:00",
        ),
        facility("hospital", km_north=0.5, kind=FacilityKind.HOSPITAL),
        facility("gp", km_north=0.3, specialities=(Specialist.GENERAL_PHYSICIAN,)),
        facility("clinic", km_north=0.4),
        facility("ent", km_north=0.1, specialities=(Specialist.ENT,)),
    ]
    sunday = MONDAY_11 - timedelta(days=1)
    routine = ranked_ids(
        rank(items, DELHI, Specialist.CARDIOLOGIST, Urgency.ROUTINE, sunday, 10, 5)
    )
    assert routine == {
        GroupKind.SPECIALIST: ["cardio_closed_long", "cardio_unknown", "cardio_open"],
        GroupKind.HOSPITAL: ["hospital"],
        GroupKind.GENERAL: ["gp", "clinic"],  # the ENT clinic is not a general practice
    }
    urgent = ranked_ids(rank(items, DELHI, Specialist.CARDIOLOGIST, Urgency.URGENT, sunday, 10, 5))
    # Sunday 11:00: nothing open; unknown first, then opens within 24 h, then later.
    assert urgent[GroupKind.SPECIALIST] == ["cardio_unknown", "cardio_open", "cardio_closed_long"]


def test_general_physician_search_lists_clinics_without_specialty() -> None:
    gynaecology = facility("gyn", km_north=0.2).model_copy(update={"other_speciality": True})
    items = [
        facility("gp", km_north=2, specialities=(Specialist.GENERAL_PHYSICIAN,)),
        facility("clinic", km_north=1),
        facility("ent", km_north=0.5, specialities=(Specialist.ENT,)),
        gynaecology,  # has a specialty the app does not recommend: not a general practice
    ]
    groups = ranked_ids(
        rank(items, DELHI, Specialist.GENERAL_PHYSICIAN, Urgency.ROUTINE, MONDAY_11, 10, 5)
    )
    assert groups == {GroupKind.SPECIALIST: ["gp"], GroupKind.GENERAL: ["clinic"]}


def test_per_group_limit() -> None:
    items = [facility(f"h{i}", km_north=i + 1, kind=FacilityKind.HOSPITAL) for i in range(8)]
    groups = rank(items, DELHI, Specialist.ENT, Urgency.ROUTINE, MONDAY_11, 25, 3)
    assert [r.facility.id for r in groups[0].items] == ["test:h0", "test:h1", "test:h2"]


# ----------------------------------------------------------------------------- finder


class FakeProvider:
    def __init__(
        self, name: str, result: list[Facility] | Exception, *, local: bool = False
    ) -> None:
        self.name, self.result = name, result
        self.calls: list[Any] = []
        self.local = local

    @property
    def info(self) -> ProviderInfo:
        return ProviderInfo(self.name, None if self.local else "a server", "attr", "lic")

    def search(self, area: Any, *, timeout: float) -> list[Facility]:
        self.calls.append(area)
        if isinstance(self.result, Exception):
            raise self.result
        return list(self.result)


def finder(*providers: FakeProvider, **kw: Any) -> FacilityFinder:
    return FacilityFinder(providers, FinderSettings(**kw), clock=lambda: MONDAY_11)


def test_finder_emergency_puts_numbers_first_even_without_location() -> None:
    india = load_locale("IN")
    result = finder(FakeProvider("p", [])).find(
        None, Specialist.EMERGENCY_MEDICINE, Urgency.EMERGENCY, india
    )
    assert result.status is SearchStatus.NO_LOCATION
    assert [c.number for c in result.call_first][:1] == ["112"]
    routine = finder(FakeProvider("p", [])).find(DELHI, Specialist.ENT, Urgency.ROUTINE, india)
    assert routine.call_first == ()


def test_finder_falls_back_to_next_provider_and_survives_bugs() -> None:
    broken = FakeProvider("broken", RuntimeError("bug"))
    down = FakeProvider("down", ProviderError("HTTP 503"))
    local = FakeProvider("local", [facility("h", kind=FacilityKind.HOSPITAL)], local=True)
    result = finder(broken, down, local).find(DELHI, Specialist.ENT, Urgency.ROUTINE)
    assert result.status is SearchStatus.OK and result.provider is not None
    assert result.provider.name == "local"
    assert result.provider_errors == ("broken: RuntimeError", "down: HTTP 503")


def test_finder_widens_once_then_reports_nothing_found() -> None:
    provider = FakeProvider(
        "p", [facility("far_hospital", km_north=18, kind=FacilityKind.HOSPITAL)]
    )
    result = finder(provider).find(DELHI, Specialist.ENT, Urgency.ROUTINE)
    assert result.status is SearchStatus.OK and result.radius_km == 25.0
    assert len(provider.calls) == 2
    empty = finder(FakeProvider("p", [])).find(DELHI, Specialist.ENT, Urgency.ROUTINE)
    assert empty.status is SearchStatus.NOTHING_FOUND and empty.radius_km == 25.0


def test_finder_unavailable_when_no_provider_answers() -> None:
    result = finder(FakeProvider("p", ProviderError("down"))).find(
        DELHI, Specialist.EMERGENCY_MEDICINE, Urgency.EMERGENCY, load_locale("IN")
    )
    assert result.status is SearchStatus.UNAVAILABLE
    assert result.call_first, "emergency numbers are shown even when the search fails"


def test_finder_respects_time_budget() -> None:
    provider = FakeProvider("p", [])
    result = finder(provider, timeout_seconds=0.0).find(DELHI, Specialist.ENT, Urgency.ROUTINE)
    assert result.status is SearchStatus.UNAVAILABLE and provider.calls == []


def test_providers_see_only_the_coarse_area() -> None:
    provider = FakeProvider("p", [])
    user = Coordinates(lat=28.61391, lon=77.20902)
    finder(provider).find(user, Specialist.ENT, Urgency.ROUTINE)
    assert all(area.center == Coordinates(lat=28.61, lon=77.21) for area in provider.calls)


def test_finder_logs_no_location(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    finder(FakeProvider("p", ProviderError("down"))).find(
        Coordinates(lat=28.61391, lon=77.20902), Specialist.ENT, Urgency.ROUTINE
    )
    assert "28.61" not in caplog.text and "77.20" not in caplog.text
