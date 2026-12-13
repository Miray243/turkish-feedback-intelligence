"""Train the dummy baseline and score sentiment predictions."""

from collections.abc import Sequence

from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score

from turkish_feedback.data_preparation import SENTIMENTS


def train_dummy(features, labels) -> DummyClassifier:
    """Fit a majority-class classifier on training data."""
    model = DummyClassifier(strategy="most_frequent")
    model.fit(features, labels)
    return model


def evaluate_predictions(
    labels: Sequence[str], predictions: Sequence[str]
) -> dict[str, float]:
    """Score predictions using the fixed sentiment label set."""
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(
            labels, predictions, labels=SENTIMENTS, average="macro", zero_division=0
        )),
    }
