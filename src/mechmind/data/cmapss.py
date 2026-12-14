"""Load the NASA C-MAPSS turbofan engine dataset."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
CMAPSS_DIR = PROJECT_ROOT / "data" / "raw" / "cmapss"

# The text files have no header, so we name the 26 columns ourselves
SETTING_COLUMNS = [f"op_setting_{i}" for i in range(1, 4)]
SENSOR_COLUMNS = [f"sensor_{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle"] + SETTING_COLUMNS + SENSOR_COLUMNS


def load_cmapss(split: str, subset: str = "FD001",
                data_dir: Path = CMAPSS_DIR) -> pd.DataFrame:
    """Load the 'train' or 'test' file for one subset, e.g. FD001."""
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")

    path = data_dir / f"{split}_{subset}.txt"
    # sep=r"\s+" means "one or more spaces"; the files use spaces, not commas
    df = pd.read_csv(path, sep=r"\s+", header=None)

    if df.shape[1] != len(COLUMNS):
        raise ValueError(
            f"{path.name} has {df.shape[1]} columns, expected {len(COLUMNS)}"
        )

    df.columns = COLUMNS
    return df


def load_test_rul(subset: str = "FD001", data_dir: Path = CMAPSS_DIR) -> pd.Series:
    """True remaining life for each test engine, in engine order (1, 2, ...)."""
    path = data_dir / f"RUL_{subset}.txt"
    rul = pd.read_csv(path, sep=r"\s+", header=None).iloc[:, 0]
    rul.index = range(1, len(rul) + 1)
    rul.index.name = "unit"
    rul.name = "true_rul"
    return rul