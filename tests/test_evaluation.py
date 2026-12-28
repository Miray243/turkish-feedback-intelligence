import pandas as pd
import pytest

from turkish_feedback.baseline import evaluate_predictions as baseline_evaluate
from turkish_feedback.evaluation import (
    classification_metrics,
    confidence_summary,
    error_counts,
    evaluate_predictions,
    incorrect_rows,
    paired_error_counts,
    prediction_rows,
    sample_errors,
    sentiment_confusion_matrix,
)


def test_paired_counts_compare_each_row_by_position():
    labels = pd.Series(["negative", "neutral", "positive", "neutral"], index=[9, 6, 7, 1])
    first = ["negative", "positive", "positive", "negative"]
    second = ["negative", "negative", "neutral", "neutral"]
    counts = paired_error_counts(labels, first, second)
    assert counts == {"both_correct": 1, "both_wrong": 1, "first_only": 1, "second_only": 1}
    assert sum(counts.values()) == len(labels)
    with pytest.raises(ValueError, match="same number"):
        paired_error_counts(labels, first[:-1], second)
    with pytest.raises(ValueError, match="same number"):
        paired_error_counts(labels, first, second[:-1])


def test_classification_metrics_and_matrix_keep_fixed_class_order():
    labels = ["positive", "negative", "positive"]
    predictions = ["negative", "negative", "positive"]
    report = classification_metrics(labels, predictions)
    assert list(report)[:3] == ["negative", "neutral", "positive"]
    assert report["negative"] == pytest.approx(
        {"precision": 0.5, "recall": 1, "f1-score": 2 / 3, "support": 1}
    )
    assert report["neutral"] == dict.fromkeys(report["negative"], 0)
    assert report["macro avg"]["f1-score"] == pytest.approx(4 / 9)
    assert report["weighted avg"]["f1-score"] == pytest.approx(2 / 3)
    assert sentiment_confusion_matrix(labels, predictions).tolist() == [
        [1, 0, 0], [0, 0, 0], [1, 0, 1]
    ]
    assert baseline_evaluate(labels, predictions) == evaluate_predictions(labels, predictions)


def test_error_counts_and_confidence_align_by_position():
    rows = prediction_rows(
        pd.Series(["neutral", "positive", "neutral"], index=[10, 11, 12]),
        ["negative", "positive", "negative"],
        [[0.6, 0.2, 0.2], [0.05, 0.05, 0.9], [0.8, 0.1, 0.1]],
    )
    assert rows["confidence"].tolist() == [0.6, 0.9, 0.8]
    errors = incorrect_rows(rows)
    assert errors.index.tolist() == [0, 2]
    assert error_counts(errors).to_dict() == {("neutral", "negative"): 2}
    assert confidence_summary(rows) == pytest.approx({"correct": 0.9, "incorrect": 0.7})


def test_sampling_is_repeatable_and_handles_small_and_empty_groups():
    errors = pd.DataFrame({
        "sentiment": ["neutral"] * 3,
        "prediction": ["positive"] * 3,
        "confidence": [0.5, 0.6, 0.7],
    })
    first = sample_errors(errors, "neutral", "positive", n=2)
    pd.testing.assert_frame_equal(first, sample_errors(errors, "neutral", "positive", n=2))
    assert len(first) == 2
    assert len(sample_errors(errors, "neutral", "positive", n=5)) == 3
    assert sample_errors(errors, "neutral", "negative").empty


@pytest.mark.parametrize(
    ("prediction", "expected"),
    [
        ("positive", {"correct": 0.8, "incorrect": None}),
        ("negative", {"correct": None, "incorrect": 0.8}),
    ],
)
def test_confidence_summary_returns_none_for_empty_groups(prediction, expected):
    assert confidence_summary(
        prediction_rows(["positive"], [prediction], [[0.8, 0.2]])
    ) == expected


@pytest.mark.parametrize(
    "evaluate", [evaluate_predictions, classification_metrics, sentiment_confusion_matrix]
)
def test_mismatched_label_and_prediction_lengths(evaluate):
    with pytest.raises(ValueError, match="same number of rows"):
        evaluate(["negative"], [])


def test_prediction_rows_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same number of rows"):
        prediction_rows(["negative"], [], [[1.0]])
    with pytest.raises(ValueError, match="one row per label"):
        prediction_rows(["negative"], ["negative"], [[1.0], [1.0]])
