import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from turkish_feedback.linear_model import build_pipeline, train_linear_model


TRAIN_TEXTS = [
    "çok kötü ürün", "çok kötü paket",
    "ortalama kalite ürün", "ortalama kalite paket",
    "çok güzel ürün", "çok güzel paket",
]
TRAIN_LABELS = ["negative", "negative", "neutral", "neutral", "positive", "positive"]
EVALUATION_TEXTS = ["çok kötü kargo", "ortalama kalite kargo", "çok güzel kargo"]


def test_pipeline_configuration():
    pipeline = build_pipeline()
    assert list(pipeline.named_steps) == ["tfidf", "classifier"]
    params = pipeline.get_params()
    assert params["tfidf__ngram_range"] == (1, 2)
    assert params["tfidf__min_df"] == 2
    assert params["tfidf__max_features"] == 50000
    assert params["classifier__max_iter"] == 1000
    assert params["classifier__alpha"] == 1.0
    assert params["classifier__solver"] == "lbfgs"


def test_train_and_predict_from_raw_text():
    pipeline = train_linear_model(TRAIN_TEXTS, TRAIN_LABELS)
    assert pipeline.predict(EVALUATION_TEXTS).tolist() == ["negative", "neutral", "positive"]


def test_predict_preserves_vocabulary_and_idf():
    pipeline = train_linear_model(TRAIN_TEXTS, TRAIN_LABELS)
    vectorizer = pipeline.named_steps["tfidf"]
    vocabulary_before = vectorizer.vocabulary_.copy()
    idf_before = vectorizer.idf_.copy()

    pipeline.predict(EVALUATION_TEXTS)

    assert vectorizer.vocabulary_ == vocabulary_before
    np.testing.assert_array_equal(vectorizer.idf_, idf_before)


def test_pipeline_matches_separate_fit_and_transform():
    pipeline = train_linear_model(TRAIN_TEXTS, TRAIN_LABELS)
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=50000)
    classifier = LogisticRegression(max_iter=1000, alpha=1.0, solver="lbfgs")
    classifier.fit(vectorizer.fit_transform(TRAIN_TEXTS), TRAIN_LABELS)

    separate_predictions = classifier.predict(vectorizer.transform(EVALUATION_TEXTS))
    np.testing.assert_array_equal(pipeline.predict(EVALUATION_TEXTS), separate_predictions)
