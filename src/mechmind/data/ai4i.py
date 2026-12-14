"""Load the AI4I 2020 dataset with clean column names."""

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[3]
AI4I_CSV = PROJECT_ROOT / "data" / "raw" / "ai4i" / "ai4i2020.csv"

# Original column name -> short, code-friendly name
COLUMN_NAMES = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "type",
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "machine_failure",
    "TWF": "twf",
    "HDF": "hdf",
    "PWF": "pwf",
    "OSF": "osf",
    "RNF": "rnf",
}

FAILURE_MODES = ["twf", "hdf", "pwf", "osf", "rnf"]


def load_ai4i(path: Path = AI4I_CSV) -> pd.DataFrame:
    """Read the CSV, check its columns and rename them."""
    df = pd.read_csv(path)

    missing = set(COLUMN_NAMES) - set(df.columns)
    if missing:
        raise ValueError(f"AI4I file is missing columns: {sorted(missing)}")

    return df.rename(columns=COLUMN_NAMES)