# Transformer data preparation

We verified label mapping and batched tokenization for `dbmdz/distilbert-base-turkish-cased` on all 38,049 prepared training records. The target GPU is an NVIDIA RTX 3050 Ti Laptop GPU with 4 GB of VRAM.

## Training sequence lengths

The mean length before truncation was 22.390864 tokens. The longest sequence contained 589 tokens.

| Minimum | P50 | P90 | P95 | P99 | Maximum |
|---:|---:|---:|---:|---:|---:|
| 3 | 15 | 46 | 61 | 109 | 589 |

| Token limit | Training records exceeding the limit | Share of training records |
|---:|---:|---:|
| 64 | 1,701 | 4.47% |
| 128 | 225 | 0.59% |
| 256 | 33 | 0.09% |
| 512 | 1 | 0.0026% |

We chose **`max_length=128`** for the first experiment. This limit preserves the complete sequence for 37,824 training records (99.41%). Raising the limit from 64 to 128 avoids truncating 1,476 additional records. Raising it again to 256 preserves another 192 complete sequences and doubles the maximum sequence length. With 4 GB of VRAM, 128 is a starting point for checking memory use during training.

## Labels and tokenization

| Sentiment | Label ID |
|---|---:|
| `negative` | 0 |
| `neutral` | 1 |
| `positive` | 2 |

The training split had zero missing labels. After batched tokenization, the Hugging Face Dataset retained all 38,049 rows and contained `labels`, `input_ids`, and `attention_mask`. Truncation limits sequence length while keeping each record. During training, dynamic padding will extend sequences to the longest sequence in each batch.

## Two-step GPU capacity check

Run `python scripts/smoke_test_transformer.py` from the repository root with CUDA-enabled PyTorch, the `transformer` extra and `data/processed/train.parquet`. The script reads only the training text and sentiment columns. It checks the CPU forward pass on the first four records for finite loss and a logits shape of `(4, 3)`.

The GPU loop reuses the first 16 sequences of length 128 after truncation and before padding for both optimizer steps. Each step accumulates gradients over four micro-batches of four records. FP16 autocast uses a CUDA GradScaler with `init_scale=1024.0`. AdamW uses `lr=2e-5` and `foreach=False`. The script checks each loss and verifies that the classifier weights are finite and change after each step.

| Run on NVIDIA GeForce RTX 3050 Ti Laptop GPU (4 GB) | Classifier updates | Peak allocated (MiB) | Peak reserved (MiB) |
|---|---:|---:|---:|
| Original manual run | 2/2 | 1268.32470703125 | 1472 |
| Script rerun with PyTorch 2.11.0+cu128 | 2/2 | 1268.32470703125 | 1472 |

Peak counters were reset immediately before the optimizer loop. Allocated memory covers live tensors. Reserved memory includes memory held by the PyTorch caching allocator. Both are reported in MiB (bytes divided by 1,048,576).

This short run verifies that two updates fit on the target GPU under these conditions.

## One-epoch pilot

Run `python scripts/train_transformer.py --mode pilot` with the model and tokenizer already cached locally. The script uses offline mode. The optional `transformer` extra includes Accelerate for Trainer and scikit-learn for the shared sentiment metrics. CUDA-enabled PyTorch is a separate prerequisite.

The script reads only prepared train and novel-text validation. The preflight check found zero shared product IDs, source/review ID pairs, normalized texts or non-missing duplicate group IDs across those two splits. Seed 42 selects rows without replacement within each split. In negative, neutral, positive order the pilot uses 22/21/21 training rows and 16/16/16 validation rows. Sampling precedes tokenization. Each batch uses dynamic padding up to 128 tokens.

Both modes use FP16, seed 42, AdamW with learning rate 2e-5, `foreach=False` and `fused=False`, and a batch size of four. Four micro-batches contribute to each update on one GPU. Trainer evaluates and saves after each epoch and loads the highest novel-text validation Macro-F1 checkpoint. Each run creates a unique directory under `artifacts/transformer/pilot/` or `artifacts/transformer/full/`. The mode is required. The full configuration specifies three epochs.

### Gradient accumulation correction

In Transformers 5.27.1, Trainer inferred that DistilBERT handled accumulation normalization because its forward method accepted extra keyword arguments. The classification head computed mean cross-entropy per micro-batch and ignored `num_items_in_batch`. Trainer therefore summed four micro-batch means for both backpropagation and reporting. With four equal micro-batches, the original gradients before clipping were four times the single-batch reference in a synthetic FP32 check.

The script sets `trainer.model_accepts_loss_kwargs = False` for this classifier. Trainer divides each loss by the actual number of micro-batches in the current group before backward and logging. This also covers a short final group. With 38,049 rows on one GPU, 2,378 groups of 16 leave one row. Its single micro-batch has divisor 1. If a group mixes different micro-batch sizes, averaging micro-batch means can give unequal weight to individual rows.

The CPU regression test compares each parameter's gradient element by element with a single-batch reference for 16 rows and final groups of one and eight rows. Dropout, clipping and parameter changes are disabled for the comparison. Both pilots used the same seed, sampling recipe and hyperparameters. The historical column preserves the original logged values. The corrected column comes from a separate run.

| Pilot observation on RTX 3050 Ti Laptop GPU | Historical (`run-od5km2p8`) | Corrected (`run-lylmmuvv`) |
|---|---:|---:|
| Epochs completed | 1 | 1 |
| Actual AdamW steps with classifier weight changes | 4/4 | 4/4 |
| Trainer-reported training loss | 4.402710 | 1.100677 |
| Validation loss | 1.102478 | 1.102458 |
| Validation accuracy | 0.291667 | 0.291667 |
| Validation Macro-F1 | 0.244444 | 0.244444 |
| Trainer runtime including epoch evaluation and saving | 2.7182 s | 2.406 s |
| Peak allocated / reserved GPU memory during training | 1250.27 / 1362 MiB | 1250.27 / 1362 MiB |
| Matching class predictions after local checkpoint reload | 48/48 | 48/48 |

An AdamW post-step hook compared finite classifier weights with the preceding snapshot after each actual optimizer call. This catches FP16 steps skipped by the gradient scaler. The script loaded a fresh model from `checkpoint-4` and compared its predictions with the selected model in evaluation mode. Peak memory excludes this separate reload check.

The pilot verifies training, evaluation and checkpoint handling on a small balanced sample. Its metrics are diagnostic only.

## Novel validation results

The final Trainer state in `run-vs3p8nd2/checkpoint-7137` records three epochs. Epoch 2 had the highest novel-text validation Macro-F1 under the [baseline evaluation protocol](baseline_results.md). Trainer selected `checkpoint-4758`. Epoch 1 had the lowest validation loss.

| Epoch | Step | Validation loss | Accuracy | Macro-F1 |
|---|---:|---:|---:|---:|
| 1 | 2379 | 0.663191 | 0.723527 | 0.638926 |
| **2** | **4758** | 0.665552 | 0.728651 | 0.672512 |
| 3 | 7137 | 0.681042 | 0.728437 | 0.671080 |

Run `python scripts/evaluate_transformer.py --checkpoint artifacts/transformer/full/run-vs3p8nd2/checkpoint-4758` from the repository root. The script loads the local tokenizer and classifier in evaluation mode, uses dynamic padding with a 128-token limit and batches of four, and fits the TF-IDF and Logistic Regression pipeline on prepared train only. Both models receive the same ordered 4,684 novel validation rows. The final test split remains reserved.

| Model | Accuracy | Macro-F1 |
|---|---:|---:|
| Logistic Regression | 0.715200683176772 | 0.6324526757727194 |
| DistilBERT | 0.7286507258753202 | 0.6725122813171108 |

| DistilBERT class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| negative | 0.7653 | 0.8270 | 0.7950 | 1948 |
| neutral | 0.4308 | 0.3881 | 0.4083 | 938 |
| positive | 0.8293 | 0.7998 | 0.8143 | 1798 |

DistilBERT confusion matrix with actual labels on rows and predictions on columns:

| Actual / predicted | negative | neutral | positive |
|---|---:|---:|---:|
| negative | 1611 | 250 | 87 |
| neutral | 365 | 364 | 209 |
| positive | 129 | 231 | 1438 |

| Paired outcome | Rows |
|---|---:|
| Both correct | 3050 |
| Both wrong | 971 |
| Only DistilBERT correct | 363 |
| Only Logistic Regression correct | 300 |

Both wrong includes different incorrect predictions for the same row. The four counts match the exploratory evaluation. DistilBERT correctly classified 364 neutral rows versus 233 for Logistic Regression. Its mean maximum softmax probability was 0.760471. Calibration remains unmeasured.
