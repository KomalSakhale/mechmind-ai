import pytest

from mechmind.models.ai4i_training import (balanced_failure_weight,
                                           cross_validate_model, make_model)
from test_ai4i_pipeline import fake_machines


def test_unknown_model_name_raises():
    with pytest.raises(ValueError, match="Unknown model"):
        make_model("magic_forest")


@pytest.mark.parametrize("model_name", ["published_rules", "logistic_regression",
                                        "random_forest", "xgboost"])
def test_cross_validation_returns_all_metrics(model_name):
    train = fake_machines(n=300)
    metrics = cross_validate_model(make_model(model_name), train, n_splits=3)
    for name in ["precision", "recall", "f1", "pr_auc", "roc_auc"]:
        assert 0.0 <= metrics[name] <= 1.0
        assert f"{name}_std" in metrics


def test_balanced_failure_weight_is_normal_per_failure():
    assert balanced_failure_weight([0] * 90 + [1] * 10) == pytest.approx(9.0)


def test_failure_weight_reaches_each_model():
    weight = 9.0
    lr = make_model("logistic_regression", weight).named_steps["classifier"]
    rf = make_model("random_forest", weight).named_steps["classifier"]
    xgb = make_model("xgboost", weight).named_steps["classifier"]
    assert lr.class_weight == {0: 1, 1: weight}
    assert rf.class_weight == {0: 1, 1: weight}
    assert xgb.get_params()["scale_pos_weight"] == weight


def test_no_weight_by_default():
    assert make_model("random_forest").named_steps["classifier"].class_weight is None
    xgb = make_model("xgboost").named_steps["classifier"]
    assert xgb.get_params()["scale_pos_weight"] == 1.0