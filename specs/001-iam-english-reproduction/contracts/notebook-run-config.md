# Notebook Run Configuration Contract

The notebooks expose a small configuration cell. Values that define the reproduction protocol must be recorded in the run manifest and cannot change during resume. A new experiment requires a new run name/config fingerprint.

## Shared fields

| Field | OCR | SEN | Contract |
|---|---|---|---|
| `MODE` | `smoke`, `preflight`, `train` | `smoke`, `preflight`, `train` | `smoke` validates a tiny pipeline path; `preflight` exercises one full paper-sized batch; `train` runs toward the configured total epoch target. Neither preflight mode produces a paper result. |
| `IAM_ROOT` | Required/resolvable | Required/resolvable | Must contain IAM metadata, split lists and image paths. Fail with missing paths/counts rather than silently selecting another dataset. |
| `RUN_NAME` | Required | Required | Stable for all resumes of one config; change for a new configuration. |
| `SEED` | 42 | 42 | Set Python/NumPy/PyTorch CPU and CUDA RNGs before loader/model construction. |
| `IMAGE_SIZE` | `[124, 1751]` | `[124, 1751]` | Output image tensor `[1,124,1751]`. |
| `TARGET_EPOCHS` | 400 | 400 | Total desired epochs across sessions, not extra epochs after resume. |
| `LEARNING_RATE` | `0.0005` | `0.0005` | Fixed RMSProp LR. No scheduler. |
| `PRECISION` | FP32 | FP32 | AMP disabled for these reproduction runs. |
| `RESUME` | `auto`, explicit checkpoint path, or empty | Same | Resume only if the saved run contract exactly matches current config; smoke/preflight weights are not full-run best checkpoints. |
| `OUTPUT_ROOT` | `/kaggle/working/weights` default | Same | Save `best.pt`, `last.pt`, history and run manifest under task/run-specific subdirectory. |

## OCR fields

| Field | Contract |
|---|---|
| `VARIANT` | One of `M1`, `M2`, `M3`; mapped exactly to the switches below. |
| `USE_HAM` | M1 false; M2/M3 true. When false, disable SEB and SimAM/PFM attention modules while retaining residual CNN operations. |
| `USE_VISUAL_CONTEXT` | M1/M2 false; M3 true. M3 concatenates visual and context features before classification. |
| `BATCH_SIZE` | 20 global samples; OCR defaults to one GPU (GPU 0). Any runtime fit issue must be reported before train; do not silently alter batch. |
| `AUGMENTATION` | Train only; rotation/shear candidates, probabilities and order exactly as FR-007; before resize/padding. Off for validation and test. No `RandomAffine`. |
| `LOSS` | CTC with sum reduction; do not divide by batch. Alphabet/order from IAM source, `_` blank index 0. |
| `CHECKPOINT_SELECTION` | Minimum validation1 CER; WER tie-break; earlier epoch on remaining ties. Test evaluation occurs only after selection is locked. |
| `DECODE` | Greedy CTC, collapse repeats then remove blank; no language model/lexicon. Apply the transcript normalization and micro-aggregation rules in FR-009. |

## SEN fields

| Field | Contract |
|---|---|
| `BATCH_SIZE` | 64 global; on two GPUs, each full batch distributes as 32 per GPU. Last partial batch may be smaller. |
| `GPU_IDS` | `[0,1]` only when runtime detects both T4 devices. Fail preflight if either is missing; log device names and memory. |
| `PARALLELISM` | `torch.nn.DataParallel` for the current notebook adaptation. Record implementation and visible GPU IDs. |
| `AUGMENTATION` | Disabled on SEN train and holdout. |
| `ARCHITECTURE` | Four conv blocks, channels `1→16→32→64→128`, no BatchNorm, one BiLSTM, 283 writer classes, and remaining code-derived details from FR-017. |
| `LOSS` | Identification cross entropy on writer IDs. |
| `CHECKPOINT_SELECTION` | Highest top-1 accuracy on the filtered IAM-train writer holdout. Validation1/test are not used for SEN selection. |

## Required preflight output

Before `MODE=train`, print or persist:

- Python, PyTorch, CUDA, GPU IDs/names and total memory.
- Raw, `ok`, and final usable counts for each partition; writer counts and holdout exclusion IDs.
- Image tensor and model manifest, including OCR attention/fusion flags, SEN BatchNorm state, classifier dimensions and output shapes.
- Actual per-device batch size and peak allocated memory after one full paper-sized forward/backward/update.
- CTC feasibility, finite loss/gradients, and strict save/reload result.

If any required contract fails, do not start the 400-epoch run. Keep all smoke/preflight outputs separate from research result directories.
