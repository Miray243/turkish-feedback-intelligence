import pandas as pd
import pytest

from scripts.explore_dataset import analyze_train, count_novel_rows
from turkish_feedback.data_preparation import get_sentiment


@pytest.mark.parametrize("rating", [True, "2", 2.5, 0, 6, float("inf"), pd.NA])
def test_invalid_ratings_do_not_produce_labels(rating):
    assert get_sentiment(rating) is None


def test_train_quality_and_simulation_count_each_removed_row_once():
    frame = pd.DataFrame({
        "review_text": ["A", " A ", "A", "B", " B ", "C", None, 123, " \t", "D", "A"],
        "rating": [1, 2, 5, 4, 5, 3, 4, 4, 4, None, 7],
    })
    report = analyze_train(frame)
    assert report["total_records"] == 11
    assert report["missing_text"] == report["invalid_text"] == 1
    assert report["empty_normalized_text"] == 1
    assert report["missing_rating"] == report["invalid_rating"] == 1
    assert report["rating_distribution"] == {1: 1, 2: 1, 3: 1, 4: 4, 5: 2}
    assert report["sentiment_distribution"] == {"negative": 2, "neutral": 1, "positive": 6}
    assert report["unique_normalized_text"] == 4
    assert report["repeated_text_groups"] == 2
    assert report["duplicates_after_first"] == 4
    assert report["rows_in_repeated_groups"] == 6
    assert report["conflicting_sentiment_groups"] == 1
    assert report["rows_in_conflicting_sentiment_groups"] == 4
    assert report["same_sentiment_repeated_groups"] == 1
    assert report["multiple_rating_groups"] == 2
    simulation = report["simulation"]
    assert simulation["ineligible_rows"] == 5
    assert simulation["conflict_removed"] == 3
    assert simulation["duplicate_removed"] == 1
    assert simulation["total_removed"] == 9
    assert simulation["estimated_records"] == 2
    assert simulation["by_class"]["positive"] == {
        "before": 3,
        "conflict_removed": 1,
        "duplicate_removed": 1,
        "removed": 2,
        "after": 1,
        "loss_pct": 66.67,
    }


def test_novel_rows_exclude_missing_and_reference_texts_but_count_repeated_rows():
    assert count_novel_rows(pd.Series(["A", "B", "C", "C", None]), {"A", "B"}) == 2
