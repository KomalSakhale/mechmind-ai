"""Physics-based features for the AI4I dataset."""

import numpy as np
import pandas as pd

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