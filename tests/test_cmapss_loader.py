import pandas as pd
import pytest

from mechmind.data.cmapss import COLUMNS, load_cmapss, load_test_rul


def write_rows(path, n_columns, n_rows=3):
    """Write a space-separated file like the NASA ones (trailing spaces too)."""
    lines = [" ".join(["1"] * n_columns) + "  " for _ in range(n_rows)]
    path.write_text("\n".join(lines) + "\n")


def test_train_file_gets_26_named_columns(tmp_path):
    write_rows(tmp_path / "train_FD001.txt", len(COLUMNS))
    df = load_cmapss("train", data_dir=tmp_path)
    assert list(df.columns) == COLUMNS
    assert len(df) == 3


def test_wrong_column_count_raises(tmp_path):
    write_rows(tmp_path / "train_FD001.txt", 25)
    with pytest.raises(ValueError, match="expected 26"):
        load_cmapss("train", data_dir=tmp_path)


def test_unknown_split_raises():
    with pytest.raises(ValueError, match="split"):
        load_cmapss("validation")


def test_rul_is_indexed_by_engine(tmp_path):
    (tmp_path / "RUL_FD001.txt").write_text("112 \n98 \n69 \n")
    rul = load_test_rul(data_dir=tmp_path)
    assert list(rul.index) == [1, 2, 3]
    assert rul.loc[2] == 98