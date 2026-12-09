from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
from pydantic import ValidationError

from triage.data.ddxplus import DDXPlusRelease
from triage.domain import Specialist, Urgency
from triage.knowledge.conditions import load_condition_map

DDXPLUS_PATHOLOGY_COUNT = 49


def test_condition_map_is_well_formed() -> None:
    cmap = load_condition_map()
    assert len(cmap.conditions) == DDXPLUS_PATHOLOGY_COUNT
    assert cmap.review_status == "draft"  # flip only after a documented clinician review
    by_name = cmap.by_name()
    assert by_name["Possible NSTEMI / STEMI"].primary_specialist is Specialist.EMERGENCY_MEDICINE
    assert by_name["Pulmonary embolism"].urgency is Urgency.EMERGENCY
    assert by_name["Pancreatic neoplasm"].urgency is Urgency.ROUTINE  # severe, not an emergency
    levels = Counter(c.reference_urgency for c in cmap.conditions)
    assert levels == {"EMERGENCY": 11, "URGENT": 13, "ROUTINE": 25}
    assert {c.name for c in cmap.conditions if c.pediatric_predominant} == {
        "Bronchiolitis",
        "Croup",
    }


def test_condition_map_rejects_unknown_specialist(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text(
        "version: '0'\nreview_status: draft\nconditions:\n"
        "  - {name: X, reference_urgency: ROUTINE, primary_specialist: astrologer}\n"
    )
    with pytest.raises(ValidationError):
        load_condition_map(path)


def test_condition_map_rejects_duplicates(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text(
        "version: '0'\nreview_status: draft\nconditions:\n"
        "  - {name: X, reference_urgency: ROUTINE, primary_specialist: ent}\n"
        "  - {name: X, reference_urgency: ROUTINE, primary_specialist: ent}\n"
    )
    with pytest.raises(ValidationError, match="Duplicate"):
        load_condition_map(path)


def test_condition_map_rejects_primary_in_alternatives(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text(
        "version: '0'\nreview_status: draft\nconditions:\n"
        "  - {name: X, reference_urgency: ROUTINE, primary_specialist: ent, alternatives: [ent]}\n"
    )
    with pytest.raises(ValidationError, match="repeated"):
        load_condition_map(path)


def test_diff_against_fixture(mini_release: DDXPlusRelease) -> None:
    missing, unknown = load_condition_map().diff_against(mini_release.conditions)
    assert missing == set()  # all three fixture pathologies use real DDXPlus names
    assert len(unknown) == DDXPLUS_PATHOLOGY_COUNT - 3


@pytest.mark.real_data
def test_condition_map_matches_real_release(real_ddxplus_dir: Path) -> None:
    release = DDXPlusRelease.from_dir(real_ddxplus_dir)
    missing, unknown = load_condition_map().diff_against(release.conditions)
    assert (missing, unknown) == (set(), set())


@pytest.mark.real_data
def test_real_release_definitions_cross_reference(real_ddxplus_dir: Path) -> None:
    release = DDXPlusRelease.from_dir(real_ddxplus_dir)
    assert len(release.conditions) == DDXPLUS_PATHOLOGY_COUNT
    assert len(release.evidences) == 223  # per the DDXPlus README
    assert release.validate_definitions() == []
    # Known upstream quirk: five antecedents whose parent question is not in the release.
    assert release.orphan_questions() == {
        "E_37": "E_36",
        "E_69": "E_68",
        "E_87": "E_85",
        "E_118": "E_117",
        "E_123": "E_122",
    }
    assert release.parent_of("E_69") == "E_69"
