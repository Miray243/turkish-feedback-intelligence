"""Measure overlap between dataset splits."""

from unicodedata import normalize

import pandas as pd


AUDIT_COLUMNS = ["product_id", "source", "review_id", "review_text", "dup_group_id"]


def calculate_overlap(left: pd.Series, right: pd.Series) -> dict[str, int]:
    """Count shared keys and the rows they affect on each side."""
    left = left.dropna()
    right = right.dropna()

    overlap = set(left) & set(right)

    unique_overlap = len(overlap)
    left_affected_rows = left.isin(overlap).sum()
    right_affected_rows = right.isin(overlap).sum()

    return {
        "unique_overlap": unique_overlap,
        "left_affected_rows": int(left_affected_rows),
        "right_affected_rows": int(right_affected_rows),
    }


def normalize_review_text(value: object) -> str | None:
    """Return the normalized text key, if one exists."""
    if not isinstance(value, str):
        return None
    return " ".join(normalize("NFC", value).split()) or None


def build_audit_keys(split: pd.DataFrame) -> dict[str, pd.Series]:
    """Prepare the four keys used to compare a split with other splits."""
    review_ids = split[["source", "review_id"]].dropna()
    return {
        "product_id": split["product_id"],
        "(source, review_id)": pd.Series(
            list(zip(review_ids["source"], review_ids["review_id"], strict=True)),
            dtype=object,
        ),
        "normalized_review_text": split["review_text"].map(normalize_review_text),
        "dup_group_id": split["dup_group_id"],
    }
