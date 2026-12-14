import pandas as pd
import pytest

from mechmind.data.ai4i import COLUMN_NAMES, load_ai4i


def make_csv(tmp_path, columns):
    """Write a one-row CSV with the given columns and return its path."""
    path = tmp_path / "ai4i_sample.csv"
    pd.DataFrame([[0] * len(columns)], columns=columns).to_csv(path, index=False)
    return path


def test_columns_are_renamed(tmp_path):
    path = make_csv(tmp_path, list(COLUMN_NAMES))
    df = load_ai4i(path)
    assert list(df.columns) == list(COLUMN_NAMES.values())


def test_missing_column_raises_clear_error(tmp_path):
    columns = [c for c in COLUMN_NAMES if c != "Torque [Nm]"]
    path = make_csv(tmp_path, columns)
    with pytest.raises(ValueError, match="Torque"):
        load_ai4i(path)