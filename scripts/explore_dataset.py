"""Report aggregate quality metrics without writing prepared datasets."""

import json
from pathlib import Path

import pandas as pd

from turkish_feedback.data_preparation import (
    RATING_TO_SENTIMENT,
    SENTIMENTS,
    clean_train,
    eligible_rows,
    novel_text_mask,
    train_loss_report,
    validate_rows,
)
from turkish_feedback.dataset_audit import normalize_review_text


DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def analyze_train(frame: pd.DataFrame) -> dict:
    validated, quality = validate_rows(frame)
    sentiment = validated["sentiment"]
    rating = validated["rating"]
    valid_text = validated["feedback_text"].dropna()
    eligible = eligible_rows(validated)
    kept, conflict_rows, duplicates = clean_train(eligible)
    conflicts = conflict_rows["feedback_text"].unique()
    text_counts = valid_text.value_counts()
    label_counts = eligible.groupby("feedback_text")["sentiment"].nunique()
    rating_counts = rating[sentiment.notna()].value_counts()
    return {
        "total_records": len(frame),
        **quality,
        "rating_distribution": {
            stars: int(rating_counts.get(stars, 0)) for stars in RATING_TO_SENTIMENT
        },
        "sentiment_distribution": {
            label: int((sentiment == label).sum()) for label in SENTIMENTS
        },
        "unique_normalized_text": len(text_counts),
        "repeated_text_groups": int((text_counts > 1).sum()),
        "duplicates_after_first": int(valid_text.duplicated().sum()),
        "rows_in_repeated_groups": int(valid_text.duplicated(keep=False).sum()),
        "conflicting_sentiment_groups": len(conflicts),
        "rows_in_conflicting_sentiment_groups": int(valid_text.isin(conflicts).sum()),
        "same_sentiment_repeated_groups": int(
            ((label_counts == 1) & (eligible.groupby("feedback_text").size() > 1)).sum()
        ),
        "multiple_rating_groups": int((eligible.groupby("feedback_text")["rating"].nunique() > 1).sum()),
        "simulation": train_loss_report(eligible, kept, conflict_rows, duplicates, len(frame)),

    }


def count_novel_rows(text: pd.Series, reference: set[str]) -> int:
    return int(novel_text_mask(text, reference).sum())


def read_split(split: str, columns: list[str]) -> pd.DataFrame:
    path = DATA_DIR / split / f"{split}-00000-of-00001.parquet"
    return pd.read_parquet(path, columns=columns, engine="pyarrow")


def main() -> None:
    train = read_split("train", ["review_text", "rating", "dup_cross_split", "dup_group_id"])
    report = analyze_train(train)
    report["publisher_duplicate_checks"] = {
        "rows_with_group_id": int(train["dup_group_id"].notna().sum()),
        "unique_group_ids": int(train["dup_group_id"].nunique()),
        "rows_flagged_cross_split": int(train["dup_cross_split"].sum()),
    }

    train_text = set(train["review_text"].map(normalize_review_text).dropna())
    validation_text = read_split("validation", ["review_text"])["review_text"].map(
        normalize_review_text
    )
    test_text = read_split("test", ["review_text"])["review_text"].map(normalize_review_text)
    report["novel_text"] = {
        "validation": count_novel_rows(validation_text, train_text),
        "test": count_novel_rows(test_text, train_text | set(validation_text.dropna())),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
