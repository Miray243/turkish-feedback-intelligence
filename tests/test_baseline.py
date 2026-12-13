import pytest

from turkish_feedback.baseline import evaluate_predictions, train_dummy


def test_dummy_predicts_train_majority_on_new_features():
    model = train_dummy(
        [["İyi"], ["Güzel"], ["Kötü"]], ["positive", "positive", "negative"]
    )

    assert model.predict([["Yeni yorum"], ["Başka yorum"]]).tolist() == [
        "positive",
        "positive",
    ]


def test_metrics_include_absent_third_class_with_zero_f1():
    metrics = evaluate_predictions(
        ["negative", "negative", "positive"],
        ["negative", "negative", "negative"],
    )

    assert metrics["accuracy"] == pytest.approx(2 / 3)
    assert metrics["macro_f1"] == pytest.approx((0.8 + 0 + 0) / 3)
