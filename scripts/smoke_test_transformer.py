"""Check two mixed-precision optimizer steps on prepared training data."""

from pathlib import Path

from turkish_feedback.data_preparation import SENTIMENTS


TRAIN_PATH = Path(__file__).resolve().parents[1] / "data/processed/train.parquet"
MODEL_NAME = "dbmdz/distilbert-base-turkish-cased"
LABEL2ID = {label: index for index, label in enumerate(SENTIMENTS)}
MAX_LENGTH = 128
BATCH_SIZE = 4
ACCUMULATION_STEPS = 4


def select_long_examples(dataset):
    """Select the first complete accumulation window before padding."""
    required = BATCH_SIZE * ACCUMULATION_STEPS
    examples = []
    for row in dataset:
        if len(row["input_ids"]) == MAX_LENGTH:
            examples.append(row)
            if len(examples) == required:
                return examples
    raise ValueError(f"Need {required} sequences of length {MAX_LENGTH}, found {len(examples)}.")


def main() -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the GPU smoke test.")

    import pandas as pd
    from datasets import Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

    print("GPU:", torch.cuda.get_device_name(0))
    train = pd.read_parquet(TRAIN_PATH, columns=["feedback_text", "sentiment"])
    train["labels"] = train["sentiment"].map(LABEL2ID)
    if train["labels"].isna().any():
        raise ValueError("Missing or unknown sentiment labels in train.")
    dataset = Dataset.from_pandas(train[["feedback_text", "labels"]], preserve_index=False)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_batch(batch):
        return tokenizer(
            batch["feedback_text"], truncation=True, max_length=MAX_LENGTH,
            padding=False, return_token_type_ids=False,
        )

    tokenized = dataset.map(
        tokenize_batch, batched=True, remove_columns=["feedback_text"], keep_in_memory=True
    )
    examples = select_long_examples(tokenized)
    collate = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=len(LABEL2ID),
        label2id=LABEL2ID,
        id2label={index: label for label, index in LABEL2ID.items()},
    )
    model.eval()
    with torch.no_grad():
        outputs = model(**collate([tokenized[i] for i in range(BATCH_SIZE)]))
        if outputs.logits.shape != (BATCH_SIZE, len(LABEL2ID)) or not torch.isfinite(outputs.loss):
            raise RuntimeError("Unexpected logits shape or non-finite forward loss.")
        print("Forward pass OK. Logits shape:", tuple(outputs.logits.shape))

    model.to("cuda")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, foreach=False)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)
    torch.cuda.reset_peak_memory_stats()
    for step in range(1, 3):
        optimizer.zero_grad(set_to_none=True)
        before = model.classifier.weight.detach().clone()
        for start in range(0, len(examples), BATCH_SIZE):
            batch = collate(examples[start:start + BATCH_SIZE]).to("cuda")
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                outputs = model(**batch)
                loss = outputs.loss / ACCUMULATION_STEPS
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at optimizer step {step}.")
            scaler.scale(loss).backward()

        scaler.step(optimizer)
        scaler.update()
        weights = model.classifier.weight.detach()
        if not torch.isfinite(weights).all() or torch.equal(before, weights):
            raise RuntimeError(f"Invalid or unchanged classifier weights at step {step}.")
        print(f"Step {step}: finite losses, classifier weights updated.")

    print("Peak allocated (MiB):", torch.cuda.max_memory_allocated() / 1024**2)
    print("Peak reserved (MiB):", torch.cuda.max_memory_reserved() / 1024**2)


if __name__ == "__main__":
    main()
