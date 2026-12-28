"""Compare a local sentiment checkpoint and the linear baseline on novel validation."""

import argparse
import json
from pathlib import Path

import pandas as pd

from turkish_feedback.data_preparation import SENTIMENTS
from turkish_feedback.evaluation import (
    classification_metrics,
    evaluate_predictions,
    paired_error_counts,
    sentiment_confusion_matrix,
)
from turkish_feedback.linear_model import train_linear_model
from turkish_feedback.transformer_inference import load_checkpoint, predict_sentiments, select_device


DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
COLUMNS = ["feedback_text", "sentiment"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    device = select_device()
    tokenizer, model = load_checkpoint(args.checkpoint, device)
    validation = pd.read_parquet(DATA_DIR / "validation_novel.parquet", columns=COLUMNS)
    if validation.empty:
        raise ValueError("Novel validation must contain at least one record.")
    texts = validation["feedback_text"].tolist()
    labels = validation["sentiment"].tolist()
    transformer, confidence = predict_sentiments(texts, tokenizer, model, device)
    train = pd.read_parquet(DATA_DIR / "train.parquet", columns=COLUMNS)
    linear = train_linear_model(train["feedback_text"], train["sentiment"])
    lr = linear.predict(texts).tolist()
    counts = paired_error_counts(labels, transformer, lr)
    report = {
        "rows": len(labels),
        "class_order": SENTIMENTS,
        "mean_transformer_confidence": sum(confidence) / len(confidence),
        "paired": {
            "both_correct": counts["both_correct"],
            "both_wrong": counts["both_wrong"],
            "transformer_only": counts["first_only"],
            "logistic_regression_only": counts["second_only"],
        },
    }
    for name, predictions in (("transformer", transformer), ("logistic_regression", lr)):
        report[name] = {
            **evaluate_predictions(labels, predictions),
            "classes": classification_metrics(labels, predictions),
            "confusion_matrix": sentiment_confusion_matrix(labels, predictions).tolist(),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
