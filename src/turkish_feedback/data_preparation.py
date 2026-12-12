"""Prepare labeled feedback while keeping input frames unchanged."""

from numbers import Real

import pandas as pd

from turkish_feedback.dataset_audit import normalize_review_text


RATING_TO_SENTIMENT = {
    1: "negative",
    2: "negative",
    3: "neutral",
    4: "positive",
    5: "positive",
}
SENTIMENTS = ("negative", "neutral", "positive")


def get_sentiment(rating: object) -> str | None:
    if isinstance(rating, bool) or not isinstance(rating, Real):
        return None
    return RATING_TO_SENTIMENT.get(rating)


def validate_rows(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Attach normalized text and weak labels, and count input quality issues."""
    raw_text = frame["review_text"]
    text = raw_text.map(normalize_review_text).astype("string")
    is_string = raw_text.map(lambda value: isinstance(value, str))
    rating = frame["rating"]
    sentiment = rating.map(get_sentiment).astype("string")
    validated = frame.drop(columns="review_text").copy()
    validated["feedback_text"] = text
    validated["sentiment"] = sentiment
    return validated, {
        "missing_text": int(raw_text.isna().sum()),
        "invalid_text": int((raw_text.notna() & ~is_string).sum()),
        "empty_normalized_text": int((is_string & text.isna()).sum()),
        "missing_rating": int(rating.isna().sum()),
        "invalid_rating": int((rating.notna() & sentiment.isna()).sum()),
    }


def eligible_rows(validated: pd.DataFrame) -> pd.DataFrame:
    """Keep rows with both a normalized comment and a valid label."""
    valid = validated["feedback_text"].notna() & validated["sentiment"].notna()
    return validated.loc[valid].copy()


def clean_train(eligible: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return kept rows, conflicting rows, and subsequent duplicate rows."""
    label_counts = eligible.groupby("feedback_text")["sentiment"].nunique()
    conflicts = label_counts[label_counts > 1].index
    conflict_mask = eligible["feedback_text"].isin(conflicts)
    remaining = eligible.loc[~conflict_mask]
    duplicate_mask = remaining.duplicated(subset=["feedback_text", "sentiment"])
    return (
        remaining.loc[~duplicate_mask].copy(),
        eligible.loc[conflict_mask].copy(),
        remaining.loc[duplicate_mask].copy(),
    )


def train_loss_report(
    eligible: pd.DataFrame,
    kept: pd.DataFrame,
    conflicts: pd.DataFrame,
    duplicates: pd.DataFrame,
    input_count: int,
) -> dict:
    """Summarize disjoint removals and class counts."""
    before_counts = eligible["sentiment"].value_counts()
    conflict_counts = conflicts["sentiment"].value_counts()
    duplicate_counts = duplicates["sentiment"].value_counts()
    after_counts = kept["sentiment"].value_counts()
    simulation = {}
    for label in SENTIMENTS:
        before = int(before_counts.get(label, 0))
        after = int(after_counts.get(label, 0))
        removed = before - after
        simulation[label] = {
            "before": before,
            "conflict_removed": int(conflict_counts.get(label, 0)),
            "duplicate_removed": int(duplicate_counts.get(label, 0)),
            "removed": removed,
            "after": after,
            "loss_pct": round(100 * removed / before, 2) if before else None,
        }

    return {
        "ineligible_rows": input_count - len(eligible),
        "conflict_removed": len(conflicts),
        "duplicate_removed": len(duplicates),
        "total_removed": input_count - len(kept),
        "estimated_records": len(kept),
        "by_class": simulation,
    }


def novel_text_mask(text: pd.Series, reference: set[str]) -> pd.Series:
    """Select valid normalized texts absent from an earlier split reference."""
    return text.notna() & ~text.isin(reference)


def select_novel_rows(frame: pd.DataFrame, reference: set[str]) -> pd.DataFrame:
    """Retain novel rows in input order, including repeated novel texts."""
    return frame.loc[novel_text_mask(frame["feedback_text"], reference)].copy()
