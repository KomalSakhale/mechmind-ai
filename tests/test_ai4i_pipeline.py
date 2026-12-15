import numpy as np
import pandas as pd
import pytest

from mechmind.data.ai4i import FAILURE_MODES, split_ai4i
from mechmind.features.ai4i import build_preprocessor


def fake_machines(n=200, seed=0):
    """Random but realistic-looking AI4I rows, including ID and label columns."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "udi": range(1, n + 1),
        "product_id": [f"L{i}" for i in range(n)],
        "type": rng.choice(["L", "M", "H"], n),
        "air_temp_k": rng.normal(300, 2, n),
        "process_temp_k": rng.normal(310, 1.5, n),
        "rotational_speed_rpm": rng.integers(1200, 2800, n),
        "torque_nm": rng.normal(40, 10, n),
        "tool_wear_min": rng.integers(0, 250, n),
        "machine_failure": (np.arange(n) < 10).astype(int),
    })
    for mode in FAILURE_MODES:
        df[mode] = 0
    return df


def test_output_has_only_feature_columns():
    out = build_preprocessor().fit_transform(fake_machines())
    expected = {
        "air_temp_k", "process_temp_k", "rotational_speed_rpm", "torque_nm",
        "tool_wear_min", "temp_diff_k", "power_w", "strain_min_nm",
        "type_L", "type_M", "type_H",
    }
    assert set(out.columns) == expected


def test_ids_and_labels_never_reach_the_model():
    out = build_preprocessor().fit_transform(fake_machines())
    forbidden = {"udi", "product_id", "machine_failure", *FAILURE_MODES}
    assert not forbidden & set(out.columns)


def test_numbers_are_scaled_on_training_data():
    out = build_preprocessor().fit_transform(fake_machines())
    assert out["torque_nm"].mean() == pytest.approx(0, abs=1e-9)
    assert out["torque_nm"].std(ddof=0) == pytest.approx(1)


def test_unknown_type_is_rejected():
    preprocessor = build_preprocessor().fit(fake_machines())
    bad = fake_machines(n=1)
    bad["type"] = "X"
    with pytest.raises(ValueError):
        preprocessor.transform(bad)


def test_split_keeps_failure_rate_and_sizes():
    df = fake_machines(n=1000)
    df["machine_failure"] = [1] * 50 + [0] * 950
    train, test = split_ai4i(df)
    assert len(train) == 800 and len(test) == 200
    assert train["machine_failure"].mean() == pytest.approx(0.05)
    assert test["machine_failure"].mean() == pytest.approx(0.05)
    assert not set(train["udi"]) & set(test["udi"])