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

This short run verifies that two updates fit on the target GPU under these conditions. Full training stability, model quality and final test performance remain unverified. Model selection will use novel-text validation Macro-F1 under the [baseline evaluation protocol](baseline_results.md).
