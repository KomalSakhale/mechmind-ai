import pytest

from mechmind.models.ai4i_training import cross_validate_model, make_model
from test_ai4i_pipeline import fake_machines


def test_unknown_model_name_raises():
    with pytest.raises(ValueError, match="Unknown model"):
        make_model("magic_forest")


def test_cross_validation_returns_all_metrics():
    train = fake_machines(n=300)
    metrics = cross_validate_model(make_model("logistic_regression"), train,
                                   n_splits=3)
    for name in ["precision", "recall", "f1", "pr_auc", "roc_auc"]:
        assert 0.0 <= metrics[name] <= 1.0
        assert f"{name}_std" in metrics
        