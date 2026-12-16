import pandas as pd
import pytest

from mechmind.evaluation import classification_summary
from mechmind.models.ai4i_rules import predict_by_rules


def machine(**changes):
    """One healthy machine; keyword arguments override single values."""
    row = {
        "type": "M",
        "air_temp_k": 300.0,
        "process_temp_k": 310.0,      # 10 K gap: no heat problem
        "rotational_speed_rpm": 1500,
        "torque_nm": 40.0,            # about 6,283 W: normal power
        "tool_wear_min": 100,         # strain 4,000: far below the limit
    }
    row.update(changes)
    return row


@pytest.mark.parametrize("changes, expected", [
    ({}, 0),                                                    # healthy
    ({"process_temp_k": 308.0, "rotational_speed_rpm": 1300}, 1),  # heat
    ({"torque_nm": 20.0}, 1),                                   # power too low
    ({"torque_nm": 60.0, "rotational_speed_rpm": 1500}, 1),     # power too high
    ({"tool_wear_min": 220, "torque_nm": 56.0, "type": "L"}, 1),  # overstrain L
    ({"tool_wear_min": 220, "torque_nm": 56.0, "type": "H"}, 0),  # same, H is stronger
])
def test_rules(changes, expected):
    df = pd.DataFrame([machine(**changes)])
    assert predict_by_rules(df).iloc[0] == expected


def test_always_no_failure_has_high_accuracy_but_zero_recall():
    y_true = [1] * 3 + [0] * 97
    summary = classification_summary(y_true, [0] * 100)
    assert summary["accuracy"] == pytest.approx(0.97)
    assert summary["recall"] == 0
    assert summary["missed_failures (FN)"] == 3