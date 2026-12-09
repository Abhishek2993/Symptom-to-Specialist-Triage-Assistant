from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from triage.data.ddxplus import DDXPlusRelease
from triage.features.encoding import FeatureSpace
from triage.redflags.ddxplus_map import DEFAULT_MAP_PATH, MappingError, RedFlagMap, merge
from triage.redflags.rules import RuleSet

MAPPED: dict[str, Any] = {
    "chest_pain": {"evidence": "E_55", "any_of": ["chest"]},
    "breathlessness": {"evidence": "E_66"},
    "fever": {"evidence": "E_91"},
    "thunderclap_headache": {
        "all": [
            {"evidence": "E_55", "any_of": ["forehead"]},
            {"evidence": "E_56", "at_least": 8},
        ]
    },
    "pain_intensity": {"scale_from": "E_56"},
}


def _write(tmp_path: Path, ruleset: RuleSet, mapped: dict[str, Any]) -> Path:
    unmapped = {f.id: "not in fixture" for f in ruleset.vocabulary.findings if f.id not in mapped}
    path = tmp_path / "map.yaml"
    path.write_text(yaml.safe_dump({"version": "0.1", "mapped": mapped, "unmapped": unmapped}))
    return path


@pytest.fixture
def space(mini_release: DDXPlusRelease) -> FeatureSpace:
    return FeatureSpace(mini_release)


def test_derive_from_complete_rows(
    space: FeatureSpace, mini_release: DDXPlusRelease, ruleset: RuleSet, tmp_path: Path
) -> None:
    rmap = RedFlagMap(space, ruleset.vocabulary, _write(tmp_path, ruleset, MAPPED))
    assert rmap.mapped == tuple(
        f.id for f in ruleset.vocabulary.findings if f.id in MAPPED
    )  # vocabulary order
    complete = space.encode_patients(list(mini_release.patients("test")))
    answers = rmap.complete_answers(complete)
    # Patient 0: URTI, pain at forehead + cheek, intensity 4, fever, no breathlessness.
    assert answers[0]["chest_pain"] is False and answers[0]["fever"] is True
    assert answers[0]["breathlessness"] is False and answers[0]["pain_intensity"] == 4
    assert answers[0]["thunderclap_headache"] is False  # forehead but intensity 4 < 8
    # Patient 2: PE, chest pain, intensity 8, breathless.
    assert answers[2]["chest_pain"] is True and answers[2]["breathlessness"] is True
    assert answers[2]["pain_intensity"] == 8
    # Unmapped findings are answered "no" for simulated patients.
    assert answers[2]["suicidal_thoughts"] is False
    assert set(answers[2]) == {f.id for f in ruleset.vocabulary.findings}


def test_derive_leaves_unknown_out(space: FeatureSpace, ruleset: RuleSet, tmp_path: Path) -> None:
    rmap = RedFlagMap(space, ruleset.vocabulary, _write(tmp_path, ruleset, MAPPED))
    row = space.encode_observed(40, "F", {"E_91": True, "E_53": True})
    answers = rmap.derive(row)[0]
    assert answers == {"fever": True}  # E_55 / E_56 / E_66 not asked yet
    with pytest.raises(ValueError, match="fully observed"):
        rmap.complete_answers(row)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"fever": {"evidence": "E_999"}}, "unknown evidence"),
        ({"fever": {"evidence": "E_55"}}, "give any_of or at_least"),
        ({"fever": {"evidence": "E_91", "at_least": 1}}, "ordinal"),
        ({"fever": {"evidence": "E_91", "any_of": ["x"]}}, "categorical or multi-choice"),
        ({"fever": {"evidence": "E_55", "any_of": ["elbow"]}}, "0 values meaning"),
        ({"fever": {"any": []}}, "non-empty list"),
        ({"fever": {"evidence": "E_91", "bogus": 1}}, "unexpected keys"),
        ({"pain_intensity": {"scale_from": "E_91"}}, "scale_from"),
    ],
)
def test_invalid_maps_rejected(
    space: FeatureSpace,
    ruleset: RuleSet,
    tmp_path: Path,
    change: dict[str, Any],
    message: str,
) -> None:
    with pytest.raises(MappingError, match=message):
        RedFlagMap(space, ruleset.vocabulary, _write(tmp_path, ruleset, MAPPED | change))


def test_every_finding_listed_exactly_once(
    space: FeatureSpace, ruleset: RuleSet, tmp_path: Path
) -> None:
    path = _write(tmp_path, ruleset, MAPPED)
    raw = yaml.safe_load(path.read_text())
    raw["unmapped"].pop("suicidal_thoughts")
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(MappingError, match="missing findings"):
        RedFlagMap(space, ruleset.vocabulary, path)
    raw["unmapped"]["suicidal_thoughts"] = "x"
    raw["unmapped"]["fever"] = "duplicate"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(MappingError, match="both mapped and unmapped"):
        RedFlagMap(space, ruleset.vocabulary, path)
    raw["unmapped"].pop("fever")
    raw["unmapped"]["suicidal_thoughts"] = " "
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(MappingError, match="reason"):
        RedFlagMap(space, ruleset.vocabulary, path)


def test_merge_only_escalates() -> None:
    screening = {"fever": False, "chest_pain": True, "pain_intensity": 6, "seizure": "unsure"}
    derived = {"fever": True, "chest_pain": False, "pain_intensity": 3, "seizure": False}
    merged = merge(screening, derived)
    assert merged["fever"] is True  # later yes escalates
    assert merged["chest_pain"] is True  # later no never de-escalates
    assert merged["pain_intensity"] == 6
    assert merged["seizure"] == "unsure"  # "not sure" is kept
    assert merge({}, {"fever": True}) == {"fever": True}


@pytest.mark.real_data
def test_shipped_map_against_real_release(real_ddxplus_dir: Path, ruleset: RuleSet) -> None:
    space = FeatureSpace(DDXPlusRelease.from_dir(real_ddxplus_dir))
    rmap = RedFlagMap(space, ruleset.vocabulary, DEFAULT_MAP_PATH)
    assert len(rmap.mapped) == 23
    assert len(rmap.unmapped) == 8
    blank = np.full((1, space.n_columns), np.nan, dtype=np.float32)
    assert rmap.derive(blank) == [{}]
