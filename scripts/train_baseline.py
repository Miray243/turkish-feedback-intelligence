"""Run the dummy baseline on prepared validation splits."""

from pathlib import Path

import pandas as pd

from turkish_feedback.baseline import evaluate_predictions, train_dummy


DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
COLUMNS = ["feedback_text", "sentiment"]


def main() -> None:
    train = pd.read_parquet(DATA_DIR / "train.parquet", columns=COLUMNS)
    model = train_dummy(train[["feedback_text"]], train["sentiment"])
    print("Train:", len(train))

    for name in ("full", "novel"):
        validation = pd.read_parquet(DATA_DIR / f"validation_{name}.parquet", columns=COLUMNS)
        predictions = model.predict(validation[["feedback_text"]])
        metrics = evaluate_predictions(validation["sentiment"].tolist(), predictions.tolist())
        print(f"{name} validation: {len(validation)}")
        print(f"{name} validation accuracy: {metrics['accuracy']}")
        print(f"{name} validation Macro-F1: {metrics['macro_f1']}")


if __name__ == "__main__":
    main()
