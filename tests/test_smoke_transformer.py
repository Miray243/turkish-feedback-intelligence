import pytest

from scripts.smoke_test_transformer import LABEL2ID, select_long_examples


def test_smoke_label_order():
    assert LABEL2ID == {"negative": 0, "neutral": 1, "positive": 2}


def test_select_first_sixteen_full_length_examples_in_order():
    rows = [{"input_ids": [1] * 127}]
    rows.extend({"input_ids": [i] * 128} for i in range(17))
    selected = select_long_examples(rows)
    assert [row["input_ids"][0] for row in selected] == list(range(16))


def test_insufficient_full_length_examples():
    with pytest.raises(ValueError, match="Need 16 sequences of length 128, found 15"):
        select_long_examples([{"input_ids": [1] * 128}] * 15)
