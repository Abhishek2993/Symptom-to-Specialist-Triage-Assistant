"""LightGBM multiclass model trained on masked (partially observed) records.

LightGBM learns a direction for missing values at every split, so "not asked" (NaN) is a
first-class input rather than being confused with "no". This only works if the training data
contains missing values in the same pattern as deployment, hence masking augmentation
(:meth:`triage.features.encoding.FeatureSpace.sample_known`).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import numpy.typing as npt

from triage.features.encoding import FeatureSpace
from triage.models.base import FloatArray

DEFAULT_PARAMS: dict[str, Any] = {
    "objective": "multiclass",
    "learning_rate": 0.1,
    "num_leaves": 63,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "deterministic": True,
    "force_row_wise": True,
}


class GradientBoostedModel:
    def __init__(self, space: FeatureSpace, booster: lgb.Booster | None = None) -> None:
        self.space = space
        self.classes = space.classes
        self.booster = booster

    def fit(
        self,
        features: npt.NDArray[np.float32],
        labels: npt.NDArray[np.int64],
        valid_features: npt.NDArray[np.float32],
        valid_labels: npt.NDArray[np.int64],
        *,
        params: Mapping[str, Any] | None = None,
        num_boost_round: int = 500,
        early_stopping_rounds: int = 30,
        seed: int = 0,
    ) -> GradientBoostedModel:
        full_params = {**DEFAULT_PARAMS, **(params or {})}
        full_params.update(num_class=len(self.classes), seed=seed)
        categorical = self.space.categorical_columns
        train = lgb.Dataset(features, labels, categorical_feature=categorical, free_raw_data=True)
        valid = lgb.Dataset(
            valid_features, valid_labels, categorical_feature=categorical, reference=train
        )
        self.booster = lgb.train(
            full_params,
            train,
            num_boost_round=num_boost_round,
            valid_sets=[valid],
            callbacks=[lgb.early_stopping(early_stopping_rounds, verbose=False)],
        )
        return self

    def predict_log_proba(self, features: npt.NDArray[np.float32]) -> FloatArray:
        if self.booster is None:
            raise RuntimeError("model is not fitted")
        probs = np.asarray(
            self.booster.predict(features, num_iteration=self.booster.best_iteration),
            dtype=np.float64,
        )
        result: FloatArray = np.log(np.clip(probs, 1e-12, 1.0))
        return result

    def save(self, path: Path) -> None:
        if self.booster is None:
            raise RuntimeError("model is not fitted")
        self.booster.save_model(str(path), num_iteration=self.booster.best_iteration)

    @classmethod
    def load(cls, path: Path, space: FeatureSpace) -> GradientBoostedModel:
        return cls(space, lgb.Booster(model_file=str(path)))
