"""Build and train the TF-IDF sentiment classifier."""

from collections.abc import Iterable

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


def build_pipeline() -> Pipeline:
    """Create an unfitted TF-IDF and Logistic Regression pipeline."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_features=50000
        )),
        ("classifier", LogisticRegression(
            max_iter=1000, alpha=1.0, solver="lbfgs"
        )),
    ])


def train_linear_model(texts: Iterable[str], labels: Iterable[str]) -> Pipeline:
    """Fit both pipeline steps on the supplied training rows."""
    pipeline = build_pipeline()
    pipeline.fit(list(texts), list(labels))
    return pipeline
