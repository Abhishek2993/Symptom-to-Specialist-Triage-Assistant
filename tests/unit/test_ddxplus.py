from __future__ import annotations

import csv
import io
import zipfile
from pathlib import Path

import pytest

from triage.data.ddxplus import (
    DataType,
    DDXPlusFormatError,
    DDXPlusRelease,
    Evidence,
    Patient,
    iter_patients,
    parse_evidence_token,
    parse_patient_row,
)
from triage.domain import Urgency

# ------------------------------------------------------------------ evidence tokens


@pytest.mark.parametrize(
    ("token", "expected"),
    [
        ("E_48", Evidence("E_48")),
        ("E_54_@_V_161", Evidence("E_54", "V_161")),
        ("E_56_@_4", Evidence("E_56", 4)),
        ("E_56_@_10", Evidence("E_56", 10)),
    ],
)
def test_parse_evidence_token(token: str, expected: Evidence) -> None:
    assert parse_evidence_token(token) == expected


@pytest.mark.parametrize("token", ["", "_@_V_1", "E_54_@_"])
def test_parse_evidence_token_rejects_malformed(token: str) -> None:
    with pytest.raises(DDXPlusFormatError):
        parse_evidence_token(token)


# ------------------------------------------------------------------ definitions


def test_load_definitions(mini_release: DDXPlusRelease) -> None:
    assert set(mini_release.conditions) == {"URTI", "Pneumonia", "Pulmonary embolism"}
    pe = mini_release.conditions["Pulmonary embolism"]
    assert pe.severity == 2
    assert pe.icd10_id == "I26.9"
    assert pe.symptoms == frozenset({"E_66", "E_53", "E_55", "E_56"})

    location = mini_release.evidences["E_55"]
    assert location.data_type is DataType.MULTI_CHOICE
    assert not location.is_group_root
    assert location.meaning_en("V_160") == "chest"
    assert location.meaning_en("V_999") == "V_999"
    assert mini_release.evidences["E_53"].is_group_root
    assert mini_release.evidences["E_56"].possible_values[-1] == 10


def test_definitions_cross_reference_cleanly(mini_release: DDXPlusRelease) -> None:
    assert mini_release.validate_definitions() == []


def test_orphan_question_is_treated_as_top_level(mini_release_dir: Path) -> None:
    path = mini_release_dir / "release_evidences.json"
    path.write_text(
        path.read_text().replace(
            '"code_question": "E_53", "question_fr": "Intensit',
            '"code_question": "E_999", "question_fr": "Intensit',
        )
    )
    release = DDXPlusRelease.from_dir(mini_release_dir)
    assert release.orphan_questions() == {"E_56": "E_999"}
    assert release.parent_of("E_56") == "E_56"
    assert release.parent_of("E_55") == "E_53"
    assert release.validate_definitions() == []


def test_definitions_detect_dangling_reference(mini_release_dir: Path) -> None:
    path = mini_release_dir / "release_conditions.json"
    path.write_text(path.read_text().replace('"E_66": {}', '"E_999": {}', 1))
    issues = DDXPlusRelease.from_dir(mini_release_dir).validate_definitions()
    assert any("E_999" in issue for issue in issues)


def test_key_name_mismatch_is_rejected(mini_release_dir: Path) -> None:
    path = mini_release_dir / "release_conditions.json"
    path.write_text(path.read_text().replace('"URTI": {', '"Common cold": {', 1))
    with pytest.raises(DDXPlusFormatError, match="Common cold"):
        DDXPlusRelease.from_dir(mini_release_dir)


# ------------------------------------------------------------------ patients


def test_iter_patients_from_zip(mini_release: DDXPlusRelease) -> None:
    patients = list(mini_release.patients("train"))
    assert len(patients) == 5
    first = patients[0]
    assert first.age == 18
    assert first.sex == "M"
    assert first.pathology == "URTI"
    assert Evidence("E_55", "V_108") in first.evidences
    assert Evidence("E_56", 4) in first.evidences
    assert first.differential[0] == ("URTI", 0.6)
    assert first.evidence_names >= {"E_91", "E_55", "E_56"}


def test_iter_patients_limit(mini_release: DDXPlusRelease) -> None:
    assert len(list(mini_release.patients("test", limit=2))) == 2


def test_iter_patients_from_plain_csv() -> None:
    fixture = Path(__file__).parents[1] / "fixtures" / "ddxplus_mini" / "patients.csv"
    assert len(list(iter_patients(fixture))) == 5


def test_zip_with_several_members_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("a", "AGE\n")
        archive.writestr("b", "AGE\n")
    with pytest.raises(DDXPlusFormatError, match="expected one member"):
        list(iter_patients(path))


def test_missing_split_raises(mini_release: DDXPlusRelease) -> None:
    (mini_release.root / "release_test_patients.zip").unlink()
    with pytest.raises(FileNotFoundError):
        mini_release.split_path("test")


def _row(**overrides: str) -> dict[str, str]:
    row = {
        "AGE": "30",
        "SEX": "F",
        "PATHOLOGY": "URTI",
        "EVIDENCES": "['E_91', 'E_201']",
        "INITIAL_EVIDENCE": "E_91",
        "DIFFERENTIAL_DIAGNOSIS": "[['URTI', 1.0]]",
    }
    row.update(overrides)
    return row


@pytest.mark.parametrize(
    "overrides",
    [
        {"SEX": "X"},
        {"EVIDENCES": "not a literal ["},
        {"EVIDENCES": "'E_91'"},
        {"DIFFERENTIAL_DIAGNOSIS": "__import__('os')"},  # never executed
    ],
)
def test_parse_patient_row_rejects_bad_rows(overrides: dict[str, str]) -> None:
    with pytest.raises(DDXPlusFormatError):
        parse_patient_row(_row(**overrides))


def test_parse_patient_row_missing_column() -> None:
    row = _row()
    del row["AGE"]
    with pytest.raises(DDXPlusFormatError, match="AGE"):
        parse_patient_row(row)


def test_round_trip_through_csv_writer() -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(_row()))
    writer.writeheader()
    writer.writerow(_row())
    parsed = next(csv.DictReader(io.StringIO(buffer.getvalue())))
    assert parse_patient_row(parsed).evidences == (Evidence("E_91"), Evidence("E_201"))


# ------------------------------------------------------------------ patient validation


def _patient(**kwargs: object) -> Patient:
    base: dict[str, object] = {
        "age": 30,
        "sex": "F",
        "pathology": "URTI",
        "evidences": (Evidence("E_91"), Evidence("E_201")),
        "initial_evidence": "E_91",
        "differential": (("URTI", 0.7), ("Pneumonia", 0.3)),
    }
    base.update(kwargs)
    return Patient(**base)  # type: ignore[arg-type]


def test_all_fixture_patients_are_valid(mini_release: DDXPlusRelease) -> None:
    for patient in mini_release.patients("train"):
        assert mini_release.validate_patient(patient) == []


@pytest.mark.parametrize(
    ("kwargs", "fragment"),
    [
        ({"pathology": "Gout"}, "unknown pathology"),
        ({"age": -1}, "negative age"),
        ({"evidences": (Evidence("E_91"), Evidence("E_000"))}, "unknown evidence"),
        ({"evidences": (Evidence("E_91", "V_1"),)}, "carries a value"),
        ({"evidences": (Evidence("E_91"), Evidence("E_56"))}, "lacks value"),
        ({"evidences": (Evidence("E_91"), Evidence("E_56", 11))}, "not allowed"),
        (
            {"evidences": (Evidence("E_91"), Evidence("E_56", 3), Evidence("E_56", 4))},
            "repeated",
        ),
        ({"initial_evidence": "E_66"}, "initial evidence"),
        ({"differential": (("URTI", 0.5), ("Pneumonia", 0.2))}, "sum to"),
        ({"differential": (("Gout", 1.0),)}, "in differential"),
        ({"differential": (("URTI", 1.5), ("Pneumonia", -0.5))}, "out of range"),
    ],
)
def test_validate_patient_detects_problems(
    mini_release: DDXPlusRelease, kwargs: dict[str, object], fragment: str
) -> None:
    issues = mini_release.validate_patient(_patient(**kwargs))
    assert any(fragment in issue for issue in issues), issues


def test_multi_choice_may_repeat(mini_release: DDXPlusRelease) -> None:
    evidences = (Evidence("E_91"), Evidence("E_55", "V_89"), Evidence("E_55", "V_108"))
    assert mini_release.validate_patient(_patient(evidences=evidences)) == []


# ------------------------------------------------------------------ domain


def test_urgency_max_is_most_urgent() -> None:
    assert max(Urgency.ROUTINE, Urgency.EMERGENCY, Urgency.URGENT) is Urgency.EMERGENCY
    assert Urgency.ROUTINE < Urgency.URGENT < Urgency.EMERGENCY
