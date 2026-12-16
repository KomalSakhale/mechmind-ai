"""Shared evaluation helpers, so every model is scored the same way."""

from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)


def classification_summary(y_true, y_pred) -> dict:
    """Confusion-matrix counts and the main metrics for 0/1 predictions."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "caught_failures (TP)": int(tp),
        "missed_failures (FN)": int(fn),
        "false_alarms (FP)": int(fp),
        "correct_normal (TN)": int(tn),
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }