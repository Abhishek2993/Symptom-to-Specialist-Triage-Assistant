from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from triage.data.ddxplus import DDXPlusRelease, Patient
from triage.features.encoding import FeatureSpace


@pytest.fixture
def space(mini_release: DDXPlusRelease) -> FeatureSpace:
    return FeatureSpace(mini_release)


def test_layout(space: FeatureSpace) -> None:
    # Evidences sorted numerically, not as strings.
    assert space.evidences == ("E_53", "E_55", "E_56", "E_66", "E_91", "E_201", "E_204")
    assert space.classes == ("Pneumonia", "Pulmonary embolism", "URTI")
    kinds = [c.kind for c in space.columns]
    assert kinds == [
        "age",
        "sex",
        "binary",  # E_53
        "multi",
        "multi",
        "multi",
        "multi",  # E_55: one column per location
        "ordinal",  # E_56
        "binary",
        "binary",
        "binary",  # E_66, E_91, E_201
        "categorical",  # E_204
    ]
    assert space.n_columns == 12
    assert space.categorical_columns == [11]
    assert space.columns_of("E_55") == [3, 4, 5, 6]
    # Parents: E_55 and E_56 are follow-ups of E_53; the rest are roots.
    parents = {space.evidences[i]: space.evidences[p] for i, p in enumerate(space.parent)}
    assert parents["E_55"] == "E_53" and parents["E_56"] == "E_53"
    assert parents["E_91"] == "E_91"


def _patients(release: DDXPlusRelease) -> list[Patient]:
    return list(release.patients("test"))


def test_encode_complete_patients(space: FeatureSpace, mini_release: DDXPlusRelease) -> None:
    patients = _patients(mini_release)
    matrix = space.encode_patients(patients)
    assert matrix.shape == (5, 12)
    assert not np.isnan(matrix).any()
    first = matrix[0]  # URTI, 18, M: E_91, E_201, E_53, E_55 V_89+V_108, E_56 4, E_204 V_10
    assert first[0] == 18 and first[1] == 1.0
    assert first[2] == 1.0  # E_53
    assert list(first[3:7]) == [0.0, 1.0, 1.0, 0.0]  # default V_123 replaced
    assert first[7] == 4.0
    assert first[8] == 0.0 and first[9] == 1.0 and first[10] == 1.0
    assert first[11] == 0.0  # V_10 is category index 0
    fourth = matrix[3]  # nothing about pain: defaults
    assert list(fourth[3:7]) == [1.0, 0.0, 0.0, 0.0] and fourth[7] == 0.0
    assert list(space.labels(patients)) == [2, 0, 1, 2, 2]


def test_positive(space: FeatureSpace, mini_release: DDXPlusRelease) -> None:
    complete = space.encode_patients(_patients(mini_release))
    positive = space.positive(complete)
    e = space.evidence_index
    assert positive[0, e["E_55"]] and positive[0, e["E_56"]]
    assert not positive[0, e["E_204"]]  # V_10 is the default
    assert positive[2, e["E_204"]]
    assert not positive[3, e["E_55"]]


def test_sample_known_respects_structure(space: FeatureSpace, mini_release: DDXPlusRelease) -> None:
    complete = space.encode_patients(_patients(mini_release) * 40)
    rng = np.random.default_rng(0)
    known = space.sample_known(complete, np.full(len(complete), 0.5), rng)
    positive = space.positive(complete)
    for child in ("E_55", "E_56"):
        c, p = space.evidence_index[child], space.evidence_index["E_53"]
        # A follow-up is never known unless its parent is known.
        assert not (known[:, c] & ~known[:, p]).any()
        # Parent known and answered "no": the follow-up is settled without asking.
        settled = known[:, p] & ~positive[:, p]
        assert known[settled, c].all()
    # Rate is roughly right for root questions.
    assert 0.35 < known[:, space.evidence_index["E_91"]].mean() < 0.65


def test_apply_known_blanks_only_unknown(space: FeatureSpace, mini_release: DDXPlusRelease) -> None:
    complete = space.encode_patients(_patients(mini_release))
    known = np.zeros((5, len(space.evidences)), dtype=np.bool_)
    known[:, space.evidence_index["E_55"]] = True
    masked = space.apply_known(complete, known)
    assert not np.isnan(masked[:, :2]).any()  # age and sex always known
    assert not np.isnan(masked[:, 3:7]).any()
    assert np.isnan(masked[:, 7:]).all() and np.isnan(masked[:, 2]).all()


def test_initial_known_includes_ancestors(mini_release: DDXPlusRelease) -> None:
    space = FeatureSpace(mini_release)
    patient = _patients(mini_release)[0]
    with_child = replace(patient, initial_evidence="E_55")
    known = space.initial_known([with_child])
    assert known[0, space.evidence_index["E_55"]] and known[0, space.evidence_index["E_53"]]
    assert known[0].sum() == 2


def test_encode_observed_matches_complete(
    space: FeatureSpace, mini_release: DDXPlusRelease
) -> None:
    complete = space.encode_patients(_patients(mini_release))[0]
    observed = {
        "E_53": True,
        "E_55": frozenset({"V_89", "V_108"}),
        "E_56": 4,
        "E_66": False,
        "E_91": True,
        "E_201": True,
        "E_204": "V_10",
    }
    row = space.encode_observed(18, "M", observed)[0]
    np.testing.assert_array_equal(row, complete)
    partial = space.encode_observed(30, "F", {"E_91": True})[0]
    assert np.isnan(partial[2:]).sum() == space.n_columns - 3


@pytest.mark.parametrize(
    ("observed", "error"),
    [
        ({"E_999": True}, KeyError),
        ({"E_91": "yes"}, TypeError),
        ({"E_55": "V_89"}, TypeError),
        ({"E_55": frozenset({"V_999"})}, ValueError),
        ({"E_56": 11}, ValueError),
        ({"E_204": "V_99"}, ValueError),
        ({"E_56": True}, ValueError),
    ],
)
def test_encode_observed_rejects(
    space: FeatureSpace, observed: dict[str, object], error: type[Exception]
) -> None:
    with pytest.raises(error):
        space.encode_observed(30, "F", observed)  # type: ignore[arg-type]


def test_fingerprint_is_stable_and_layout_sensitive(mini_release: DDXPlusRelease) -> None:
    a, b = FeatureSpace(mini_release), FeatureSpace(mini_release)
    assert a.fingerprint() == b.fingerprint()
    mini_release.conditions.pop("URTI")
    assert FeatureSpace(mini_release).fingerprint() != a.fingerprint()
