from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from triage.data.ddxplus import DDXPlusRelease
from triage.features.encoding import FeatureSpace
from triage.models.base import log_softmax, softmax
from triage.models.calibration import CalibratedModel, fit_temperature, negative_log_likelihood
from triage.models.gbm import GradientBoostedModel
from triage.models.naive_bayes import NaiveBayes


@pytest.fixture
def space(mini_release: DDXPlusRelease) -> FeatureSpace:
    return FeatureSpace(mini_release)


@pytest.fixture
def data(space: FeatureSpace, mini_release: DDXPlusRelease) -> tuple[np.ndarray, np.ndarray]:  # type: ignore[type-arg]
    patients = list(mini_release.patients("train"))
    return space.encode_patients(patients), space.labels(patients)


def test_naive_bayes_matches_hand_computation(
    space: FeatureSpace,
    data: tuple[np.ndarray, np.ndarray],  # type: ignore[type-arg]
) -> None:
    x, y = data
    nb = NaiveBayes(space, alpha=1.0).fit(x, y)
    # Priors with Laplace smoothing: counts (Pneumonia 1, PE 1, URTI 3) over 5 + 3.
    np.testing.assert_allclose(np.exp(nb.log_prior), [2 / 8, 2 / 8, 4 / 8])
    # Only age (band 2: 18-40) and sex F known.
    row = np.full((1, space.n_columns), np.nan, dtype=np.float32)
    row[0, 0], row[0, 1] = 30.0, 0.0
    # Age bands per class: Pneumonia {34 -> band 2}; PE {61 -> band 3};
    # URTI {18 -> band 2, 3 -> band 0, 45 -> band 3}. 5 bands, alpha 1.
    p_age = np.array([(1 + 1) / (1 + 5), (0 + 1) / (1 + 5), (1 + 1) / (3 + 5)])
    # Sex F: Pneumonia 1/1, PE 0/1, URTI 2/3. 2 levels, alpha 1.
    p_sex = np.array([(1 + 1) / (1 + 2), (0 + 1) / (1 + 2), (2 + 1) / (3 + 2)])
    expected = np.array([2 / 8, 2 / 8, 4 / 8]) * p_age * p_sex
    np.testing.assert_allclose(np.exp(nb.predict_log_proba(row))[0], expected / expected.sum())


def test_naive_bayes_marginalises_unknown(
    space: FeatureSpace,
    data: tuple[np.ndarray, np.ndarray],  # type: ignore[type-arg]
) -> None:
    x, y = data
    nb = NaiveBayes(space).fit(x, y)
    blank = np.full((1, space.n_columns), np.nan, dtype=np.float32)
    np.testing.assert_allclose(nb.predict_log_proba(blank)[0], nb.log_prior)


def test_naive_bayes_rejects_unexpected_values(
    space: FeatureSpace,
    data: tuple[np.ndarray, np.ndarray],  # type: ignore[type-arg]
) -> None:
    x, y = data
    nb = NaiveBayes(space).fit(x, y)
    bad = x[:1].copy()
    bad[0, 2] = 0.5  # binary column
    with pytest.raises(ValueError, match="unexpected values"):
        nb.predict_log_proba(bad)
    with pytest.raises(ValueError):
        NaiveBayes(space, alpha=0.0)


def test_naive_bayes_requires_fit_and_round_trips(
    space: FeatureSpace,
    data: tuple[np.ndarray, np.ndarray],  # type: ignore[type-arg]
    tmp_path: Path,
) -> None:
    x, y = data
    with pytest.raises(RuntimeError):
        NaiveBayes(space).predict_log_proba(x)
    nb = NaiveBayes(space).fit(x, y)
    nb.save(tmp_path / "nb.npz")
    loaded = NaiveBayes.load(tmp_path / "nb.npz", space)
    np.testing.assert_allclose(loaded.predict_log_proba(x), nb.predict_log_proba(x))


def test_gbm_fit_predict_save_load(
    space: FeatureSpace,
    data: tuple[np.ndarray, np.ndarray],  # type: ignore[type-arg]
    tmp_path: Path,
) -> None:
    x, y = data
    x_big, y_big = np.tile(x, (20, 1)), np.tile(y, 20)
    model = GradientBoostedModel(space).fit(
        x_big,
        y_big,
        x,
        y,
        params={"min_data_in_leaf": 2, "num_leaves": 4},
        num_boost_round=20,
        early_stopping_rounds=5,
    )
    blank = np.full((2, space.n_columns), np.nan, dtype=np.float32)
    log_probs = model.predict_log_proba(np.vstack([x, blank]))
    assert log_probs.shape == (7, 3)
    np.testing.assert_allclose(np.exp(log_probs).sum(axis=1), 1.0, atol=1e-6)
    model.save(tmp_path / "gbm.txt")
    loaded = GradientBoostedModel.load(tmp_path / "gbm.txt", space)
    np.testing.assert_allclose(loaded.predict_log_proba(x), model.predict_log_proba(x), atol=1e-9)
    with pytest.raises(RuntimeError):
        GradientBoostedModel(space).predict_log_proba(x)


def test_temperature_recovers_known_value() -> None:
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 3, size=(20_000, 5))
    true_probs = softmax(logits / 2.0)
    labels = np.array([rng.choice(5, p=p) for p in true_probs])
    t = fit_temperature(log_softmax(logits), labels)
    assert abs(t - 2.0) / 2.0 < 0.08
    nll_fitted = negative_log_likelihood(log_softmax(logits / t), labels)
    assert nll_fitted <= negative_log_likelihood(log_softmax(logits), labels)


def test_calibrated_model_preserves_ranking(
    space: FeatureSpace,
    data: tuple[np.ndarray, np.ndarray],  # type: ignore[type-arg]
) -> None:
    x, y = data
    nb = NaiveBayes(space).fit(x, y)
    calibrated = CalibratedModel(nb, temperature=3.0)
    assert calibrated.classes == nb.classes
    np.testing.assert_array_equal(
        calibrated.predict_proba(x).argmax(axis=1), nb.predict_log_proba(x).argmax(axis=1)
    )
    np.testing.assert_allclose(calibrated.predict_proba(x).sum(axis=1), 1.0)
