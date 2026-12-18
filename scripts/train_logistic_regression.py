"""Train and evaluate the linear sentiment baseline."""

from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix

from turkish_feedback.baseline import evaluate_predictions
from turkish_feedback.data_preparation import SENTIMENTS
from turkish_feedback.linear_model import train_linear_model


DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
COLUMNS = ["feedback_text", "sentiment"]


def main() -> None:
    train = pd.read_parquet(DATA_DIR / "train.parquet", columns=COLUMNS)
    pipeline = train_linear_model(train["feedback_text"], train["sentiment"])

    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["classifier"]
    print("Vocabulary size:", len(vectorizer.get_feature_names_out()))
    print("Weights:", classifier.coef_.shape)
    print("Bias:", classifier.intercept_.shape)
    print("Iterations:", classifier.n_iter_)
    print("Confusion matrix labels:", ", ".join(SENTIMENTS))

    for name in ("full", "novel"):
        validation = pd.read_parquet(DATA_DIR / f"validation_{name}.parquet", columns=COLUMNS)
        labels = validation["sentiment"].tolist()
        predictions = pipeline.predict(validation["feedback_text"]).tolist()
        print(f"{name} validation metrics:", evaluate_predictions(labels, predictions))
        print(f"{name} validation confusion matrix:")
        print(confusion_matrix(labels, predictions, labels=SENTIMENTS))


if __name__ == "__main__":
    main()
