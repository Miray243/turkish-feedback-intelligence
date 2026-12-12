import pandas as pd
import pytest

from turkish_feedback.dataset_audit import (
    build_audit_keys,
    calculate_overlap,
    normalize_review_text,
)


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        ([10, 20, 20, 30, 30, 30], [20, 20, 30, 40], (2, 5, 3)),
        ([None, pd.NA, float("nan"), 7], [None, pd.NA, 7], (1, 1, 1)),
        ([], [1], (0, 0, 0)),
        ([1], [], (0, 0, 0)),
        ([], [], (0, 0, 0)),
        ([1, 1], [2, 2], (0, 0, 0)),
    ],
)
def test_calculate_overlap(left, right, expected):
    assert calculate_overlap(
        pd.Series(left, dtype=object), pd.Series(right, dtype=object)
    ) == dict(zip(
        ("unique_overlap", "left_affected_rows", "right_affected_rows"),
        expected,
        strict=True,
    ))


@pytest.mark.parametrize("value", [None, pd.NA, 42, "", " \t\n "])
def test_normalize_review_text_excludes_invalid_or_empty_values(value):
    assert normalize_review_text(value) is None


def test_normalize_review_text_preserves_turkish_case_punctuation_and_emoji():
    assert normalize_review_text(" \tI\u0307yi,\n  çok şık! 😊 ") == "İyi, çok şık! 😊"


def test_build_audit_keys_handles_composite_ids_and_normalized_text():
    left = pd.DataFrame({
        "product_id": [None, 1, 2, 3],
        "source": ["ab", "site", None, "site"],
        "review_id": ["c", "7", "8", None],
        "review_text": [" \t", "I\u0307yi  ürün", None, "İYİ ürün"],
        "dup_group_id": [None, 11, None, None],
    })
    right = pd.DataFrame({
        "product_id": [None, 4, 5, 6],
        "source": ["a", "site", None, "site"],
        "review_id": ["bc", "7", "8", None],
        "review_text": ["", "İyi ürün", None, "Başka"],
        "dup_group_id": [None, 11, None, None],
    })

    left_keys = build_audit_keys(left)
    right_keys = build_audit_keys(right)

    assert left_keys["(source, review_id)"].tolist() == [("ab", "c"), ("site", "7")]
    one_match = {
        "unique_overlap": 1,
        "left_affected_rows": 1,
        "right_affected_rows": 1,
    }
    assert {
        key: calculate_overlap(values, right_keys[key])
        for key, values in left_keys.items()
    } == {
        "product_id": dict.fromkeys(one_match, 0),
        "(source, review_id)": one_match,
        "normalized_review_text": one_match,
        "dup_group_id": one_match,
    }
