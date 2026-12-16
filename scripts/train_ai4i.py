"""Cross-validate an AI4I model on the training set and record it in MLflow.

Usage:  python scripts/train_ai4i.py logistic_regression
"""

import os
import sys

# Keep everything local: no usage data sent to MLflow's servers
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow  # noqa: E402

from mechmind.data.ai4i import PROJECT_ROOT, load_ai4i, split_ai4i  # noqa: E402
from mechmind.models.ai4i_training import (RANDOM_SEED,  # noqa: E402
                                           cross_validate_model, make_model)

model_name = sys.argv[1] if len(sys.argv) > 1 else "logistic_regression"

# MLflow keeps its records in one local database file (ignored by Git)
mlflow.set_tracking_uri(f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}")
mlflow.set_experiment("ai4i-failure-prediction")

train, _test = split_ai4i(load_ai4i())  # the test set is NOT used here
model = make_model(model_name)

with mlflow.start_run(run_name=model_name):
    metrics = cross_validate_model(model, train)

    mlflow.log_param("model", model_name)
    mlflow.log_param("random_seed", RANDOM_SEED)
    mlflow.log_param("train_rows", len(train))
    mlflow.log_params({
        f"clf_{k}": v for k, v in model.named_steps["classifier"].get_params().items()
    })
    mlflow.log_metrics(metrics)

print(f"5-fold cross-validation on {len(train)} training machines: {model_name}\n")
for name in ["precision", "recall", "f1", "pr_auc", "roc_auc"]:
    print(f"{name:>10}: {metrics[name]:.3f}  (+/- {metrics[name + '_std']:.3f})")