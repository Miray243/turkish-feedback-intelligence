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

## Experiment status

GPU training capacity remains unverified. Transformer training and final test evaluation are pending. The next step is to verify that a training batch fits in GPU memory. Model selection will use novel-text validation Macro-F1 under the [baseline evaluation protocol](baseline_results.md).
