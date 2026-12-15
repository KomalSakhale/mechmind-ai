import pandas as pd
import pytest

from mechmind.features.ai4i import PHYSICS_FEATURES, add_physics_features


def one_machine():
    return pd.DataFrame({
        "air_temp_k": [300.0],
        "process_temp_k": [310.0],
        "rotational_speed_rpm": [1500],
        "torque_nm": [40.0],
        "tool_wear_min": [100],
    })


def test_feature_values_are_correct():
    row = add_physics_features(one_machine()).iloc[0]
    assert row["temp_diff_k"] == pytest.approx(10.0)
    assert row["power_w"] == pytest.approx(6283.19, abs=0.01)
    assert row["strain_min_nm"] == pytest.approx(4000.0)


def test_input_is_not_changed():
    original = one_machine()
    add_physics_features(original)
    assert not set(PHYSICS_FEATURES) & set(original.columns)