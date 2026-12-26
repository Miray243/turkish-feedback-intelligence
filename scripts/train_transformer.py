"""Run a bounded pilot or an explicitly selected full Transformer experiment."""

import argparse
import json
import math
import os
from pathlib import Path
from tempfile import mkdtemp

import pandas as pd

from turkish_feedback.transformer import (
    MODEL_NAME,
    SEED,
    compute_metrics,
    create_model,
    prepare_frame,
    sample_pilot,
    tokenize_dataset,
    training_options,
)


ROOT = Path(__file__).resolve().parents[1]


def new_run_dir(mode: str) -> Path:
    parent = ROOT / "artifacts" / "transformer" / mode
    parent.mkdir(parents=True, exist_ok=True)
    return Path(mkdtemp(prefix="run-", dir=parent))


def load_split(name: str, pilot_size: int | None):
    path = ROOT / "data" / "processed" / f"{name}.parquet"
    frame = prepare_frame(pd.read_parquet(path, columns=["feedback_text", "sentiment"]))
    return sample_pilot(frame, pilot_size) if pilot_size else frame


def create_distilbert_trainer(**kwargs):
    from transformers import Trainer

    trainer = Trainer(**kwargs)
    # DistilBERT accepts **kwargs but its mean cross-entropy ignores num_items_in_batch.
    # Let Trainer divide by the actual micro-batch count before backward and logging.
    trainer.model_accepts_loss_kwargs = False
    return trainer


def verify_checkpoint(trainer, validation, checkpoint: Path) -> None:
    """Compare the selected model and a fresh local load on the same rows."""
    import torch

    if not (checkpoint / "trainer_state.json").is_file():
        raise RuntimeError("Missing checkpoint state.")
    restored = create_model(checkpoint).to(trainer.args.device)
    restored.eval()
    trainer.model.eval()
    with torch.no_grad():
        for batch in trainer.get_eval_dataloader(validation):
            inputs = {
                key: value.to(trainer.args.device)
                for key, value in batch.items() if key != "labels"
            }
            expected = trainer.model(**inputs).logits
            actual = restored(**inputs).logits
            if not torch.equal(expected.argmax(-1), actual.argmax(-1)):
                raise RuntimeError("Reloaded checkpoint predictions differ.")
    print("Checkpoint reload verified on", len(validation), "validation rows.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("pilot", "full"), required=True)
    mode = parser.parse_args().mode
    pilot = mode == "pilot"
    os.environ["HF_HUB_OFFLINE"] = "1"

    import torch
    from transformers import (
        AutoTokenizer,
        DataCollatorWithPadding,
        TrainingArguments,
        set_seed,
    )

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Select one CUDA GPU for the configured FP16 run.")
    set_seed(SEED)
    train = load_split("train", 64 if pilot else None)
    validation = load_split("validation_novel", 48 if pilot else None)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, local_files_only=True)
    output = new_run_dir(mode)
    print("Run directory:", output)
    args = TrainingArguments(**training_options(output, pilot=pilot))
    trainer = create_distilbert_trainer(
        model=create_model(),
        args=args,
        train_dataset=tokenize_dataset(train, tokenizer),
        eval_dataset=tokenize_dataset(validation, tokenizer),
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
        optimizer_cls_and_kwargs=(
            torch.optim.AdamW, {"lr": args.learning_rate, "foreach": False, "fused": False}
        ),
    )

    updates = []
    if pilot:
        weights = trainer.model.classifier.weight.detach()
        previous = weights.clone()

        def check_update(optimizer, args, kwargs):
            if not torch.isfinite(weights).all() or torch.equal(previous, weights):
                raise RuntimeError("Invalid or unchanged classifier weights.")
            updates.append(float((weights - previous).abs().max()))
            previous.copy_(weights)

        # GradScaler can skip an optimizer call even when Trainer advances global_step.
        trainer.create_optimizer().register_step_post_hook(check_update)

    torch.cuda.reset_peak_memory_stats()
    result = trainer.train()
    print("Peak allocated (MiB):", torch.cuda.max_memory_allocated() / 1024**2)
    print("Peak reserved (MiB):", torch.cuda.max_memory_reserved() / 1024**2)
    print("Training time (s):", result.metrics["train_runtime"])
    print("Training loss:", result.training_loss)
    if pilot:
        print("Classifier max absolute changes:", updates)
        if result.global_step != 4 or len(updates) != 4:
            raise RuntimeError("Expected four completed optimizer updates.")
        if not math.isfinite(result.training_loss):
            raise RuntimeError("Non-finite training loss.")
        metrics = trainer.evaluate()
        for key in ("eval_loss", "eval_accuracy", "eval_macro_f1"):
            if not math.isfinite(metrics[key]):
                raise RuntimeError(f"Non-finite {key}.")
        print("Pilot validation:", json.dumps(metrics))
        if not trainer.state.best_model_checkpoint:
            raise RuntimeError("No best checkpoint selected.")
        verify_checkpoint(trainer, trainer.eval_dataset, Path(trainer.state.best_model_checkpoint))


if __name__ == "__main__":
    main()
