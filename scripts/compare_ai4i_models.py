"""Compare every AI4I model recorded in MLflow (latest run of each)."""

import os

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow  # noqa: E402
import pandas as pd  # noqa: E402

from mechmind.data.ai4i import PROJECT_ROOT  # noqa: E402

METRICS = ["pr_auc", "f1", "recall", "precision", "roc_auc"]

mlflow.set_tracking_uri(f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}")
runs = mlflow.search_runs(experiment_names=["ai4i-failure-prediction"],
                          order_by=["start_time DESC"])

# Keep only the newest run for each model name
latest = runs.drop_duplicates(subset="tags.mlflow.runName").set_index(
    "tags.mlflow.runName")

table = pd.DataFrame({
    name: latest[f"metrics.{name}"].round(3).astype(str)
    + " ± " + latest[f"metrics.{name}_std"].round(3).astype(str)
    for name in METRICS
})
table = table.loc[latest["metrics.pr_auc"].sort_values(ascending=False).index]
table.index.name = "model (5-fold CV, training set)"

pd.set_option("display.width", 200)
print(table.to_string())

out = PROJECT_ROOT / "reports" / "ai4i_model_comparison.csv"
out.parent.mkdir(parents=True, exist_ok=True)
table.to_csv(out)
print(f"\nSaved to {out}")