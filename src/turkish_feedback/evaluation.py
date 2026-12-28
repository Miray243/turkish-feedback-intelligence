"""Model-independent sentiment evaluation and error analysis."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from turkish_feedback.data_preparation import SENTIMENTS


def _check_lengths(labels, predictions) -> None:
    if len(labels) != len(predictions):
        raise ValueError("Labels and predictions must contain the same number of rows.")


def evaluate_predictions(
    labels: Sequence[str], predictions: Sequence[str]
) -> dict[str, float]:
    """Return accuracy and Macro-F1 over the fixed sentiment labels."""
    _check_lengths(labels, predictions)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(
            labels, predictions, labels=SENTIMENTS, average="macro", zero_division=0
        )),
    }


def paired_error_counts(labels, first, second) -> dict[str, int]:
    """Compare two prediction sequences by position against shared labels."""
    _check_lengths(labels, first)
    _check_lengths(labels, second)
    counts = {"both_correct": 0, "both_wrong": 0, "first_only": 0, "second_only": 0}
    for actual, left, right in zip(labels, first, second, strict=True):
        if left == actual and right == actual:
            counts["both_correct"] += 1
        elif left == actual:
            counts["first_only"] += 1
        elif right == actual:
            counts["second_only"] += 1
        else:
            counts["both_wrong"] += 1
    return counts


def classification_metrics(labels, predictions) -> dict:
    """Return per-class metrics and macro and weighted averages."""
    _check_lengths(labels, predictions)
    return classification_report(
        labels, predictions, labels=SENTIMENTS, output_dict=True, zero_division=0
    )


def sentiment_confusion_matrix(labels, predictions) -> np.ndarray:
    """Return counts with true labels on rows and predictions on columns."""
    _check_lengths(labels, predictions)
    return confusion_matrix(labels, predictions, labels=SENTIMENTS)


def prediction_confidence(probabilities) -> np.ndarray:
    """Return the largest class probability for each row."""
    values = np.asarray(probabilities, dtype=float)
    if values.ndim != 2 or values.shape[1] == 0:
        raise ValueError("Probabilities must be a two-dimensional array with class columns.")
    return values.max(axis=1)


def prediction_rows(labels, predictions, probabilities) -> pd.DataFrame:
    """Align labels, predictions and confidence by row position."""
    _check_lengths(labels, predictions)
    confidence = prediction_confidence(probabilities)
    if len(confidence) != len(labels):
        raise ValueError("Probabilities must contain one row per label.")
    return pd.DataFrame({
        "sentiment": list(labels),
        "prediction": list(predictions),
        "confidence": confidence,
    })


def incorrect_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """Select misclassified rows."""
    return rows.loc[rows["sentiment"] != rows["prediction"]]


def error_counts(errors: pd.DataFrame) -> pd.Series:
    """Count each true-label and predicted-label error pair."""
    return errors.groupby(["sentiment", "prediction"]).size()


def error_group(errors: pd.DataFrame, actual: str, predicted: str) -> pd.DataFrame:
    """Select a specific true-label and predicted-label error pair."""
    return errors.loc[(errors["sentiment"] == actual) & (errors["prediction"] == predicted)]


def sample_errors(
    errors: pd.DataFrame, actual: str, predicted: str, n: int = 5, random_state: int = 42
) -> pd.DataFrame:
    """Sample up to n rows from one error group."""
    group = error_group(errors, actual, predicted)
    return group.sample(n=min(n, len(group)), random_state=random_state)


def mean_confidence(rows: pd.DataFrame) -> float | None:
    """Return the mean confidence, or None for an empty group."""
    return None if rows.empty else float(rows["confidence"].mean())


def confidence_summary(rows: pd.DataFrame) -> dict[str, float | None]:
    """Return separate mean confidences for correct and incorrect predictions."""
    correct = rows["sentiment"] == rows["prediction"]
    return {
        "correct": mean_confidence(rows.loc[correct]),
        "incorrect": mean_confidence(rows.loc[~correct]),
    }
