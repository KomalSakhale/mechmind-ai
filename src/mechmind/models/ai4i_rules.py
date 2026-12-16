"""Rule-based baseline: the failure rules published with the AI4I dataset."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from mechmind.features.ai4i import add_physics_features

# Thresholds from the UCI dataset description
HDF_MAX_TEMP_DIFF_K = 8.6
HDF_MAX_SPEED_RPM = 1380
PWF_MIN_POWER_W = 3500
PWF_MAX_POWER_W = 9000
OSF_MAX_STRAIN = {"L": 11000, "M": 12000, "H": 13000}


def predict_by_rules(df: pd.DataFrame) -> pd.Series:
    """Return 1 where any heat, power or overstrain rule is broken, else 0.

    Tool wear (TWF) and random (RNF) failures are not covered: the UCI
    description says they happen at a random wear time or purely by chance.
    """
    x = add_physics_features(df)

    heat = (x["temp_diff_k"] < HDF_MAX_TEMP_DIFF_K) & (
        x["rotational_speed_rpm"] < HDF_MAX_SPEED_RPM)
    power = (x["power_w"] < PWF_MIN_POWER_W) | (x["power_w"] > PWF_MAX_POWER_W)
    overstrain = x["strain_min_nm"] > x["type"].map(OSF_MAX_STRAIN)

    return (heat | power | overstrain).astype(int)


class PublishedRulesClassifier(ClassifierMixin, BaseEstimator):
    """The published rules wrapped as a scikit-learn model.

    It learns nothing in fit(); wrapping it lets us score it with exactly the
    same cross-validation folds and metrics as the real models.
    """

    def fit(self, X, y=None):
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X):
        return predict_by_rules(X).to_numpy()

    def predict_proba(self, X):
        failure = self.predict(X).astype(float)  # only 0 or 1: no ranking
        return np.column_stack([1 - failure, failure])