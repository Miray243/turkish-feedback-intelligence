import pandas as pd
from pandas.testing import assert_frame_equal

from turkish_feedback.data_preparation import (
    clean_train,
    eligible_rows,
    select_novel_rows,
    train_loss_report,
    validate_rows,
)


def test_train_policy_keeps_first_and_accounts_for_all_removed_rows():
    raw = pd.DataFrame({
        "review_text": ["A", " A ", "A", " B ", "B", "C", None, "D"],
        "rating": [1, 2, 5, 4, 5, 3, 4, 9],
        "review_id": list(range(8)),
    })
    original = raw.copy(deep=True)
    validated, quality = validate_rows(raw)
    eligible = eligible_rows(validated)
    eligible_copy = eligible.copy(deep=True)
    kept, conflicts, duplicates = clean_train(eligible)

    assert_frame_equal(raw, original)
    assert_frame_equal(eligible, eligible_copy)
    assert quality["missing_text"] == quality["invalid_rating"] == 1
    assert kept["feedback_text"].tolist() == ["B", "C"]
    assert kept["sentiment"].tolist() == ["positive", "neutral"]
    assert kept["review_id"].tolist() == [3, 5]
    assert conflicts["review_id"].tolist() == [0, 1, 2]
    assert duplicates["review_id"].tolist() == [4]
    report = train_loss_report(eligible, kept, conflicts, duplicates, len(raw))
    assert report["total_removed"] == len(raw) - len(kept)
    assert sum(report[key] for key in (
        "ineligible_rows", "conflict_removed", "duplicate_removed"
    )) == report["total_removed"]


def test_validation_preserves_duplicates_and_test_uses_both_original_references():
    train, _ = validate_rows(pd.DataFrame({"review_text": [" A "], "rating": [9]}))
    raw_validation = pd.DataFrame({
        "review_text": ["A", "B", " B ", "C"],
        "rating": [3, 2, 5, None],
    })
    original_validation = raw_validation.copy(deep=True)
    validation, _ = validate_rows(raw_validation)
    full = eligible_rows(validation)
    full_snapshot = full.copy(deep=True)
    train_reference = set(train["feedback_text"].dropna())
    novel = select_novel_rows(full, train_reference)
    assert_frame_equal(raw_validation, original_validation)
    assert_frame_equal(full, full_snapshot)
    assert full["feedback_text"].tolist() == ["A", "B", "B"]
    assert novel["feedback_text"].tolist() == ["B", "B"]
    assert novel["sentiment"].tolist() == ["negative", "positive"]

    test = pd.DataFrame({"feedback_text": ["A", "B", "C", "D", None]})
    original_test = test.copy(deep=True)
    combined_reference = train_reference | set(validation["feedback_text"].dropna())
    assert select_novel_rows(test, combined_reference)["feedback_text"].tolist() == ["D"]
    assert_frame_equal(test, original_test)
