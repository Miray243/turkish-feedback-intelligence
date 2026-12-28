from types import SimpleNamespace

import pytest

from turkish_feedback.transformer_inference import predict_sentiments


def test_empty_input_skips_model_and_tokenizer():
    assert predict_sentiments([], None, None, "cpu") == ([], [])


@pytest.mark.parametrize("size", [0, -1, 1.5, True])
def test_invalid_batch_size(size):
    with pytest.raises(ValueError, match="batch_size"):
        predict_sentiments(["örnek"], None, None, "cpu", batch_size=size)


def test_inconsistent_label_mapping_is_rejected():
    config = SimpleNamespace(
        id2label={0: "positive", 1: "neutral", 2: "negative"},
        label2id={"negative": 0, "neutral": 1, "positive": 2},
    )
    with pytest.raises(ValueError, match="label mapping"):
        predict_sentiments(["örnek"], None, SimpleNamespace(config=config), "cpu")


def test_cpu_batches_preserve_order_and_return_maximum_softmax_scores():
    torch = pytest.importorskip("torch")
    batches = []

    class Inputs(dict):
        def to(self, device):
            assert device == "cpu"
            return self

    def tokenizer(batch, **kwargs):
        batches.append(batch)
        assert kwargs["padding"] and kwargs["truncation"]
        assert kwargs["max_length"] == 128
        assert not kwargs["return_token_type_ids"]
        return Inputs(input_ids=torch.tensor([int(item) for item in batch]))

    class Model:
        config = SimpleNamespace(
            id2label={0: "negative", 1: "neutral", 2: "positive"},
            label2id={"negative": 0, "neutral": 1, "positive": 2},
        )

        def __call__(self, input_ids):
            assert torch.is_inference_mode_enabled()
            return SimpleNamespace(logits=torch.eye(3)[input_ids] * 2)

    predictions, scores = predict_sentiments(
        ["2", "0", "1", "2", "1"], tokenizer, Model(), "cpu", batch_size=2
    )
    assert batches == [["2", "0"], ["1", "2"], ["1"]]
    assert predictions == ["positive", "negative", "neutral", "positive", "neutral"]
    assert scores == pytest.approx([0.78698604] * 5)
