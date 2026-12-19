"""Cross-validate an AI4I model on the training set and record it in MLflow.

Usage:
    python scripts/train_ai4i.py logistic_regression
    python scripts/train_ai4i.py random_forest --balanced
"""

import argparse
import os

# Keep everything local: no usage data sent to MLflow's servers
os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")

import mlflow  # noqa: E402

from mechmind.data.ai4i import PROJECT_ROOT, load_ai4i, split_ai4i  # noqa: E402
from mechmind.models.ai4i_training import (RANDOM_SEED, TARGET,  # noqa: E402
                                           balanced_failure_weight,
                                           cross_validate_model, make_model)

parser = argparse.ArgumentParser()
parser.add_argument("model_name")
parser.add_argument("--balanced", action="store_true",
                    help="weight failures by the normal-to-failure ratio")
args = parser.parse_args()

# MLflow keeps its records in one local database file (ignored by Git)
mlflow.set_tracking_uri(f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}")
mlflow.set_experiment("ai4i-failure-prediction")

train, _test = split_ai4i(load_ai4i())  # the test set is NOT used here

# The weight comes from training labels only, never from the test set
failure_weight = balanced_failure_weight(train[TARGET]) if args.balanced else None
model = make_model(args.model_name, failure_weight)
run_name = args.model_name + ("_balanced" if args.balanced else "")

with mlflow.start_run(run_name=run_name):
    metrics = cross_validate_model(model, train)

    mlflow.log_param("model", args.model_name)
    mlflow.log_param("failure_weight", failure_weight)
    mlflow.log_param("random_seed", RANDOM_SEED)
    mlflow.log_param("train_rows", len(train))
    mlflow.log_params({
        f"clf_{k}": v for k, v in model.named_steps["classifier"].get_params().items()
    })
    mlflow.log_metrics(metrics)

print(f"5-fold cross-validation on {len(train)} training machines: {run_name}")
if failure_weight:
    print(f"Each failure counts {failure_weight:.1f} times as much as a normal machine")
print()
for name in ["precision", "recall", "f1", "pr_auc", "roc_auc"]:
    print(f"{name:>10}: {metrics[name]:.3f}  (+/- {metrics[name + '_std']:.3f})")