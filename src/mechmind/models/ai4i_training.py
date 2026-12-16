"""Build AI4I models and score them with cross-validation on training data."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from mechmind.features.ai4i import INPUT_COLUMNS, build_preprocessor
from mechmind.models.ai4i_rules import PublishedRulesClassifier

RANDOM_SEED = 42
TARGET = "machine_failure"

# Metrics computed on every validation fold
CV_SCORING = {
    # zero_division=0: a fold with no failure predictions scores 0, not a warning
    "precision": make_scorer(precision_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "f1": make_scorer(f1_score, zero_division=0),
    "pr_auc": "average_precision",
    "roc_auc": "roc_auc",
}


def make_model(name: str) -> Pipeline:
    """Preprocessing + classifier in one object, so they are always saved together."""
    if name == "published_rules":
        # The rules read raw sensor columns, so they skip the preprocessing
        return Pipeline([("classifier", PublishedRulesClassifier())])

    if name == "logistic_regression":
        classifier = LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)
    elif name == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=300,      # number of trees
            n_jobs=-1,             # use every CPU core
            random_state=RANDOM_SEED,
        )
    elif name == "xgboost":
        classifier = XGBClassifier(
            n_estimators=300,      # number of boosting rounds (trees)
            learning_rate=0.1,     # how much each new tree corrects the last
            max_depth=4,           # how many questions each tree may ask
            eval_metric="aucpr",   # track PR-AUC while training
            n_jobs=-1,
            random_state=RANDOM_SEED,
        )
    else:
        raise ValueError(f"Unknown model name: {name!r}")

    return Pipeline([
        ("preprocess", build_preprocessor()),
        ("classifier", classifier),
    ])


def cross_validate_model(model: Pipeline, train: pd.DataFrame,
                         n_splits: int = 5) -> dict:
    """Average each metric over stratified folds of the training set only."""
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True,
                            random_state=RANDOM_SEED)
    scores = cross_validate(model, train[INPUT_COLUMNS], train[TARGET],
                            cv=folds, scoring=CV_SCORING)
    return {
        name: float(scores[f"test_{name}"].mean()) for name in CV_SCORING
    } | {
        f"{name}_std": float(scores[f"test_{name}"].std()) for name in CV_SCORING
    }