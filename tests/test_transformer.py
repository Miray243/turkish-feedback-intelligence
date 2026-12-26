from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from scripts import train_transformer
from turkish_feedback.transformer import (
    ID2LABEL,
    LABEL2ID,
    MAX_LENGTH,
    compute_metrics,
    prepare_frame,
    sample_pilot,
    training_options,
)


def test_labels_and_input_preservation():
    raw = pd.DataFrame({
        "feedback_text": ["iyi", "orta", "kötü"],
        "sentiment": ["positive", "neutral", "negative"],
    })
    original = raw.copy()
    prepared = prepare_frame(raw)
    assert LABEL2ID == {"negative": 0, "neutral": 1, "positive": 2}
    assert prepared["labels"].tolist() == [2, 1, 0]
    assert prepared.columns.tolist() == ["feedback_text", "labels"]
    pd.testing.assert_frame_equal(original, raw)


@pytest.mark.parametrize("label", [None, "unknown", ""])
def test_invalid_labels_fail_before_training(label):
    with pytest.raises(ValueError, match="sentiment"):
        prepare_frame(pd.DataFrame({"feedback_text": ["örnek"], "sentiment": [label]}))


def test_metrics_use_the_three_sentiments():
    prediction = SimpleNamespace(
        predictions=np.array([[4, 1, 0], [2, 0, 1], [0, 1, 3]]),
        label_ids=np.array([0, 1, 2]),
    )
    assert compute_metrics(prediction) == pytest.approx({
        "accuracy": 2 / 3, "macro_f1": (2 / 3 + 0 + 1) / 3
    })


@pytest.mark.parametrize(("size", "counts"), [(64, [22, 21, 21]), (48, [16, 16, 16])])
def test_pilot_sample_is_repeatable_without_replacement(size, counts):
    frame = pd.DataFrame({"labels": list(ID2LABEL) * 30, "feedback_text": range(90)})
    sample = sample_pilot(frame, size)
    assert sample["labels"].value_counts().sort_index().tolist() == counts
    assert sample["feedback_text"].nunique() == size
    pd.testing.assert_frame_equal(sample, sample_pilot(frame, size))


def test_missing_class_rejects_pilot():
    with pytest.raises(ValueError, match="Insufficient"):
        sample_pilot(pd.DataFrame({"labels": [0, 0, 1]}), 3)


def test_training_options_and_isolated_directories(tmp_path, monkeypatch):
    monkeypatch.setattr(train_transformer, "ROOT", tmp_path)
    pilot = train_transformer.new_run_dir("pilot")
    full = train_transformer.new_run_dir("full")
    assert pilot.parent != full.parent
    assert train_transformer.new_run_dir("pilot") != pilot
    assert MAX_LENGTH == 128
    for is_pilot, directory, epochs in [(True, pilot, 1), (False, full, 3)]:
        options = training_options(directory, pilot=is_pilot)
        assert options["output_dir"] == str(directory)
        assert options["num_train_epochs"] == epochs
        assert options["per_device_train_batch_size"] == options["per_device_eval_batch_size"] == 4
        assert options["gradient_accumulation_steps"] == 4
        assert options["learning_rate"] == 2e-5
        assert options["fp16"] is True
        assert options["seed"] == 42
        assert options["eval_strategy"] == options["save_strategy"] == "epoch"
        assert options["load_best_model_at_end"] is True
        assert options["metric_for_best_model"] == "macro_f1"
        assert options["greater_is_better"] is True
        assert options["push_to_hub"] is False
