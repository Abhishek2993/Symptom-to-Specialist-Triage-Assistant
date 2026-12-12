"""Phase 6 audit: metrics on a tiny synthetic extract (no network, no real data)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest

from triage.domain import Specialist
from triage.evaluation.facility_audit import (
    AuditConfig,
    Phase6Config,
    audit,
    completeness,
    facility_classes,
    load_config,
    name_agreement,
    nearest_km,
)
from triage.evaluation.facility_report import render, write_report
from triage.facilities.model import (
    Coordinates,
    Emergency,
    Facility,
    FacilityKind,
    SpecialitySource,
)
from triage.facilities.overture import ExtractConfig, Region
from triage.facilities.providers.local import write_extract
from triage.facilities.specialities import default_knowledge
from triage.paths import REPO_ROOT

BASE = Coordinates(lat=28.6, lon=77.2)


def make(fid: str, km: float, **kw: object) -> Facility:
    fields: dict[str, object] = {
        "id": f"t:{fid}",
        "name": fid,
        "kind": FacilityKind.CLINIC,
        "location": Coordinates(lat=BASE.lat + km / 111.2, lon=BASE.lon),
        "source": "test",
        "attribution": "test",
    }
    fields.update(kw)
    return Facility.model_validate(fields)


FACILITIES = [
    make("ed", 3, kind=FacilityKind.HOSPITAL, emergency=Emergency.YES, phone="1"),
    make("hosp", 1, kind=FacilityKind.HOSPITAL),
    make(
        "City Heart Clinic",
        6,
        specialities=(Specialist.CARDIOLOGIST,),
        speciality_source=SpecialitySource.TAG,
    ),
    make(
        "Neuro Care",
        2,
        specialities=(Specialist.NEUROLOGIST,),
        speciality_source=SpecialitySource.NAME,
    ),
    make("gp", 0.5),
    make("skin", 0.2, other_speciality=True),
]


def test_classes_and_general_practice() -> None:
    classes = facility_classes(FACILITIES, [Specialist.CARDIOLOGIST, Specialist.NEUROLOGIST])
    ids = {k: [f.id for f in v] for k, v in classes.items()}
    assert ids["emergency_department"] == ["t:ed"]
    assert ids["hospital"] == ["t:ed", "t:hosp"]
    assert ids["general_practice"] == ["t:gp"]  # not the dermatology clinic
    assert ids["neurologist:tag"] == [] and ids["neurologist:any"] == ["t:Neuro Care"]


def test_nearest_km() -> None:
    points = np.array([[BASE.lat, BASE.lon]])
    assert nearest_km(points, FACILITIES[:2])[0] == pytest.approx(1.0, abs=0.01)
    assert np.isinf(nearest_km(points, [])[0])


def test_completeness() -> None:
    c = completeness(FACILITIES)
    assert c["facilities"] == 6 and c["phone"] == pytest.approx(1 / 6)
    assert c["speciality_from_category"] == pytest.approx(1 / 6)
    assert completeness([])["phone"] is None


def test_name_agreement() -> None:
    result = name_agreement(FACILITIES, default_knowledge(), [Specialist.CARDIOLOGIST])
    row = result["per_specialist"]["cardiologist"]
    assert (row["tagged"], row["name_says"], row["precision"], row["recall"]) == (1, 1, 1.0, 1.0)


def test_audit_end_to_end(tmp_path: Path) -> None:
    extract = ExtractConfig(
        release="test",
        output_dir=tmp_path / "extracts",
        regions=(
            Region(name="town", label="Town", setting="urban", bbox=(77.1, 28.5, 77.3, 28.7)),
        ),
    )
    out = extract.out()
    write_extract(FACILITIES, out / "town.jsonl")
    points = [[BASE.lat, BASE.lon], [BASE.lat + 0.5, BASE.lon]]  # the second is ~55 km away
    (out / "town.points.json").write_text(json.dumps(points))
    (out / "manifest.json").write_text(
        json.dumps(
            {
                "regions": {
                    "town": {"places": 2, "facilities": 6, "rejected_licence": 0, "sha256": {}}
                }
            }
        )
    )
    config = Phase6Config(
        name="t",
        extract=extract,
        audit=AuditConfig(
            report_dir=tmp_path / "report",
            points_per_region=2,
            at=datetime(2026, 12, 14, 11, tzinfo=ZoneInfo("Asia/Kolkata")),
            bootstrap_resamples=50,
        ),
    )
    payload = audit(config)
    town = payload["regions"]["town"]
    assert town["access"]["hospital"]["within"]["10"]["value"] == 0.5
    emergency = town["user_view"]["emergency"]["first_group"]
    assert emergency == {
        "emergency_department": 0.5,
        "hospital_ed_unconfirmed": 0.0,
        "nothing": 0.5,
    }
    cardio = town["user_view"]["cardiologist"]["first_group"]
    assert cardio["specialist"] == 0.5 and cardio["nothing"] == 0.5
    write_report(payload, tmp_path / "report")
    text = (tmp_path / "report" / "report.md").read_text()
    assert "| Town | urban |" in text and "OpenStreetMap is not measured" in text
    assert (tmp_path / "report" / "emergency_access.png").exists()
    assert render(payload) == text


def test_shipped_config() -> None:
    config = load_config(REPO_ROOT / "configs" / "phase6.yaml")
    assert config.audit.headline_radius_km in config.audit.radii_km
    assert {r.setting for r in config.extract.regions} == {"urban", "rural", "comparison"}
    assert config.audit.at.tzinfo is not None
