"""Physics-based features for the AI4I dataset."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

PHYSICS_FEATURES = ["temp_diff_k", "power_w", "strain_min_nm"]


def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with three extra columns built from the sensors."""
    out = df.copy()

    # Overheating depends on the gap between the two temperatures
    out["temp_diff_k"] = out["process_temp_k"] - out["air_temp_k"]

    # Mechanical power (W) = torque (Nm) x angular speed (rad/s)
    angular_speed = out["rotational_speed_rpm"] * 2 * np.pi / 60
    out["power_w"] = out["torque_nm"] * angular_speed

    # A worn tool under heavy force
    out["strain_min_nm"] = out["tool_wear_min"] * out["torque_nm"]

    return out


# ---------------------------------------------------------------------------
# Preprocessing pipeline: raw AI4I columns in, model-ready numbers out
# ---------------------------------------------------------------------------

SENSOR_FEATURES = [
    "air_temp_k",
    "process_temp_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]
CATEGORICAL_FEATURES = ["type"]
# The only columns the model may ever receive (no IDs, no failure modes)
INPUT_COLUMNS = CATEGORICAL_FEATURES + SENSOR_FEATURES
NUMERIC_FEATURES = SENSOR_FEATURES + PHYSICS_FEATURES


def build_preprocessor() -> Pipeline:
    """Add physics features, scale numbers and one-hot encode the type."""
    columns = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("type", OneHotEncoder(categories=[["L", "M", "H"]], sparse_output=False),
             CATEGORICAL_FEATURES),
        ],
        remainder="drop",  # anything else (IDs, labels) is thrown away
        verbose_feature_names_out=False,
    )
    pipeline = Pipeline([
        ("physics", FunctionTransformer(add_physics_features)),
        ("columns", columns),
    ])
    return pipeline.set_output(transform="pandas")