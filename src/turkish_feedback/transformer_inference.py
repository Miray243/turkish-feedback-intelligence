"""Offline Transformer inference with ordered sentiment predictions."""

from pathlib import Path

from turkish_feedback.transformer import ID2LABEL, LABEL2ID, MAX_LENGTH


def select_device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _validate_mapping(config) -> None:
    if config.id2label != ID2LABEL or config.label2id != LABEL2ID:
        raise ValueError("Checkpoint label mapping must match negative=0, neutral=1, positive=2.")


def load_checkpoint(checkpoint: Path, device):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if not checkpoint.is_dir():
        raise FileNotFoundError("A local checkpoint directory is required.")
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint, local_files_only=True)
    _validate_mapping(model.config)
    model.to(device)
    model.eval()
    return tokenizer, model


def predict_sentiments(
    texts: list[str], tokenizer, model, device, batch_size: int = 4
) -> tuple[list[str], list[float]]:
    """Return one label and its maximum softmax probability per input, in order."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if not texts:
        return [], []
    _validate_mapping(model.config)

    import torch

    predictions = []
    confidence = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            inputs = tokenizer(
                batch, padding=True, truncation=True, max_length=MAX_LENGTH,
                return_tensors="pt", return_token_type_ids=False,
            ).to(device)
            logits = model(**inputs).logits
            if logits.shape != (len(batch), len(ID2LABEL)):
                raise ValueError("Expected one row of three sentiment scores per input.")
            scores, ids = torch.softmax(logits, dim=1).max(dim=1)
            predictions.extend(model.config.id2label[i] for i in ids.tolist())
            confidence.extend(scores.tolist())
    return predictions, confidence
