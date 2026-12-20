"""Train the dummy baseline and score sentiment predictions."""

from sklearn.dummy import DummyClassifier

from turkish_feedback.evaluation import evaluate_predictions as evaluate_predictions


def train_dummy(features, labels) -> DummyClassifier:
    """Fit a majority-class classifier on training data."""
    model = DummyClassifier(strategy="most_frequent")
    model.fit(features, labels)
    return model
