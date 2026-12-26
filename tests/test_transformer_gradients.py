"""Compare actual Trainer gradients with one mean loss per optimizer group."""

import pytest

from scripts.train_transformer import create_distilbert_trainer


@pytest.mark.parametrize("tail_size", [1, 8])
def test_accumulation_matches_single_batch_gradients(tmp_path, monkeypatch, tail_size):
    torch = pytest.importorskip("torch")
    pytest.importorskip("accelerate")
    pytest.importorskip("transformers")
    from transformers import (
        DistilBertConfig,
        DistilBertForSequenceClassification,
        TrainerCallback,
        TrainingArguments,
        set_seed,
    )

    set_seed(42)
    model = DistilBertForSequenceClassification(DistilBertConfig(
        vocab_size=32, dim=12, hidden_dim=24, n_layers=1, n_heads=2, num_labels=3,
        dropout=0.0, attention_dropout=0.0, seq_classif_dropout=0.0,
    ))
    count = 16 + tail_size
    inputs = {
        "input_ids": torch.randint(1, 32, (count, 7)),
        "attention_mask": torch.ones(count, 7, dtype=torch.long),
        "labels": torch.arange(count) % 3,
    }
    rows = [{key: values[i] for key, values in inputs.items()} for i in range(count)]
    # Use the same row order for the reference and the real Trainer epoch.
    loader = torch.utils.data.DataLoader(rows, batch_size=4, shuffle=False)
    expected = []
    for start in (0, 16):
        batch = {key: values[start:start + 16] for key, values in inputs.items()}
        model.zero_grad(set_to_none=True)
        model(**batch).loss.backward()
        expected.append({
            name: param.grad.clone() for name, param in model.named_parameters()
            if param.grad is not None
        })
    model.zero_grad(set_to_none=True)

    class CheckGradients(TrainerCallback):
        def on_pre_optimizer_step(self, args, state, control, model, **kwargs):
            reference = expected[state.global_step]
            actual = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
            assert actual.keys() == reference.keys()
            assert "classifier.weight" in actual
            for name, gradient in actual.items():
                torch.testing.assert_close(gradient, reference[name], rtol=1e-5, atol=1e-7)

    # Keep weights fixed across both groups and inspect gradients before clipping.
    args = TrainingArguments(
        output_dir=str(tmp_path), use_cpu=True, num_train_epochs=1,
        per_device_train_batch_size=4, gradient_accumulation_steps=4,
        learning_rate=0.0, max_grad_norm=0.0, save_strategy="no",
        report_to="none", disable_tqdm=True,
    )
    trainer = create_distilbert_trainer(model=model, args=args, callbacks=[CheckGradients()])
    monkeypatch.setattr(trainer, "get_train_dataloader", lambda: loader)
    assert trainer.train().global_step == 2
