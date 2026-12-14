"""Print a data-quality report for the AI4I dataset."""

import pandas as pd

from mechmind.data.ai4i import FAILURE_MODES, load_ai4i

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

df = load_ai4i()

print("=== Shape (rows, columns) ===")
print(df.shape)

print("\n=== Column data types ===")
print(df.dtypes)

print("\n=== Missing values per column ===")
print(df.isna().sum())

print("\n=== Duplicates ===")
print("Fully duplicated rows:", df.duplicated().sum())
print("Duplicated UDI values:", df["udi"].duplicated().sum())
print("Duplicated Product IDs:", df["product_id"].duplicated().sum())

print("\n=== Machine type counts ===")
print(df["type"].value_counts())

print("\n=== Target: machine_failure ===")
print(df["machine_failure"].value_counts())
print(f"Failure rate: {df['machine_failure'].mean():.2%}")

print("\n=== Failure-mode counts ===")
print(df[FAILURE_MODES].sum())

print("\n=== Label consistency check ===")
any_mode = df[FAILURE_MODES].sum(axis=1) > 0
print("Failure = 1 but no mode flagged:",
      ((df["machine_failure"] == 1) & ~any_mode).sum())
print("A mode flagged but failure = 0: ",
      ((df["machine_failure"] == 0) & any_mode).sum())
print("Rows with more than one mode:   ",
      (df[FAILURE_MODES].sum(axis=1) > 1).sum())

conflict = df[(df["machine_failure"] == 0) & any_mode]
print("\nModes flagged in the 'failure = 0' rows:")
print(conflict[FAILURE_MODES].sum())

print("\n=== Numeric summary ===")
print(df.describe().round(2).T)