"""Print a data-quality report for NASA C-MAPSS FD001."""

import pandas as pd

from mechmind.data.cmapss import (SENSOR_COLUMNS, SETTING_COLUMNS,
                                  load_cmapss, load_test_rul)

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", None)

train = load_cmapss("train")
test = load_cmapss("test")
true_rul = load_test_rul()

print("=== Shapes (rows, columns) ===")
print("train:", train.shape)
print("test: ", test.shape)
print("RUL:  ", true_rul.shape)

print("\n=== Engines ===")
print("Train engines:", train["unit"].nunique())
print("Test engines: ", test["unit"].nunique())
print("RUL values:   ", len(true_rul))

print("\n=== Missing values (total) ===")
print("train:", train.isna().sum().sum(), "| test:", test.isna().sum().sum())

print("\n=== Duplicated (unit, cycle) pairs ===")
print("train:", train.duplicated(["unit", "cycle"]).sum())

print("\n=== Cycles per engine ===")
life = train.groupby("unit")["cycle"].max()
seen = test.groupby("unit")["cycle"].max()
print("Train (full life until failure):")
print(life.describe().round(1))
print("Test (cut off before failure):")
print(seen.describe().round(1))

print("\n=== Do cycles run 1, 2, 3... with no gaps? ===")
gaps = train.groupby("unit")["cycle"].apply(
    lambda c: (c.diff().dropna() != 1).sum())
print("Engines with gaps:", (gaps > 0).sum())

print("\n=== Test RUL values ===")
print(true_rul.describe().round(1))

print("\n=== Settings and sensors: spread ===")
columns = SETTING_COLUMNS + SENSOR_COLUMNS
summary = pd.DataFrame({
    "unique_values": train[columns].nunique(),
    "std": train[columns].std(),
    "min": train[columns].min(),
    "max": train[columns].max(),
})
print(summary)