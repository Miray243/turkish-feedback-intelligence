"""Write prepared train and validation splits to local Parquet files."""

import json
from pathlib import Path

import pandas as pd

from turkish_feedback.data_preparation import (
    clean_train,
    eligible_rows,
    select_novel_rows,
    train_loss_report,
    validate_rows,
)


DATA_DIR = Path(__file__).resolve().parents[1] / "data"
COLUMNS = ["review_text", "rating", "product_id", "source", "review_id", "dup_group_id"]


def main() -> None:
    validated = {}
    quality = {}
    for split in ("train", "validation"):
        path = DATA_DIR / "raw" / split / f"{split}-00000-of-00001.parquet"
        frame = pd.read_parquet(path, columns=COLUMNS, engine="pyarrow")
        validated[split], quality[split] = validate_rows(frame)

    train_input = validated["train"]
    eligible_train = eligible_rows(train_input)
    train, conflicts, duplicates = clean_train(eligible_train)
    full_validation = eligible_rows(validated["validation"])
    reference = set(train_input["feedback_text"].dropna())
    novel_validation = select_novel_rows(full_validation, reference)

    report = {
        "input_quality": quality,
        "train_loss": train_loss_report(
            eligible_train, train, conflicts, duplicates, len(train_input)
        ),
        "validation_invalid_rows": len(validated["validation"]) - len(full_validation),
        "validation_seen_text_rows": len(full_validation) - len(novel_validation),
        "outputs": {},
    }
    output_dir = DATA_DIR / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "train": train,
        "validation_full": full_validation,
        "validation_novel": novel_validation,
    }
    for name, prepared in outputs.items():
        path = output_dir / f"{name}.parquet"
        prepared.to_parquet(path, engine="pyarrow", index=False)
        report["outputs"][name] = {
            "records": len(prepared),
            "sentiment_distribution": prepared["sentiment"].value_counts().to_dict(),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
