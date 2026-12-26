"""Prepare labeled splits and configure the Turkish sentiment Transformer."""

from pathlib import Path

import numpy as np
import pandas as pd

from turkish_feedback.data_preparation import SENTIMENTS
from turkish_feedback.evaluation import evaluate_predictions


MODEL_NAME = "dbmdz/distilbert-base-turkish-cased"
MAX_LENGTH = 128
SEED = 42
LABEL2ID = {label: index for index, label in enumerate(SENTIMENTS)}
ID2LABEL = {index: label for label, index in LABEL2ID.items()}


def prepare_frame(frame: pd.DataFrame) -> pd.DataFrame:
    labels = frame["sentiment"].map(LABEL2ID)
    if labels.isna().any():
        raise ValueError("Missing or invalid sentiment labels.")
    return pd.DataFrame({"feedback_text": frame["feedback_text"], "labels": labels})


def sample_pilot(frame: pd.DataFrame, size: int) -> pd.DataFrame:
    """Sample without replacement, balancing the three labels in a stable order."""
    if size < len(SENTIMENTS) or size > len(frame):
        raise ValueError("Pilot size must cover all classes and fit the available rows.")
    quota, extra = divmod(size, len(SENTIMENTS))
    groups = []
    for label_id in ID2LABEL:
        group = frame.loc[frame["labels"] == label_id]
        count = quota + int(label_id < extra)
        if len(group) < count:
            raise ValueError(f"Insufficient pilot rows for class {label_id}.")
        groups.append(group.sample(n=count, random_state=SEED))
    return pd.concat(groups).sample(frac=1, random_state=SEED).reset_index(drop=True)


def tokenize_dataset(frame: pd.DataFrame, tokenizer):
    from datasets import Dataset

    dataset = Dataset.from_pandas(frame, preserve_index=False)

    def tokenize_batch(batch):
        return tokenizer(
            batch["feedback_text"], truncation=True, max_length=MAX_LENGTH,
            padding=False, return_token_type_ids=False,
        )

    return dataset.map(
        tokenize_batch, batched=True, remove_columns=["feedback_text"], keep_in_memory=True
    )


def create_model(checkpoint=MODEL_NAME):
    from transformers import AutoModelForSequenceClassification

    return AutoModelForSequenceClassification.from_pretrained(
        checkpoint, local_files_only=True, num_labels=len(SENTIMENTS),
        label2id=LABEL2ID, id2label=ID2LABEL,
    )


def training_options(output_dir: Path, *, pilot: bool) -> dict:
    """Keep the training recipe inspectable without importing GPU dependencies."""
    return dict(
        output_dir=str(output_dir),
        num_train_epochs=1 if pilot else 3,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-5,
        fp16=True,
        seed=SEED,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        save_total_limit=2,
        logging_steps=1 if pilot else 50,
        report_to="none",
        push_to_hub=False,
    )


def compute_metrics(eval_pred) -> dict[str, float]:
    predicted_ids = np.argmax(eval_pred.predictions, axis=1)
    return evaluate_predictions(
        [ID2LABEL[i] for i in eval_pred.label_ids],
        [ID2LABEL[i] for i in predicted_ids],
    )
