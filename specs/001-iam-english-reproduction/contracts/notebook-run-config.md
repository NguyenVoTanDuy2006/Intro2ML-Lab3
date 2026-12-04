# Notebook Run Configuration Contract

The notebooks expose a small configuration cell. Values that define the reproduction protocol must be recorded in the run manifest and cannot change during resume. A new experiment requires a new run name/config fingerprint.

## Shared fields

| Field | OCR | SEN | Contract |
|---|---|---|---|
| `MODE` | `smoke`, `preflight`, `train` | `smoke`, `preflight`, `train` | `smoke` validates a tiny pipeline path; `preflight` exercises one full paper-sized batch; `train` runs toward the configured total epoch target. Preflight is not a paper result. |
| `IAM_ROOT` | Required/resolvable | Required/resolvable | Must contain IAM metadata, split lists and image paths. Fail with missing paths/counts rather than silently selecting another dataset. |
| `RUN_NAME` | Required | Required | Stable for all resumes of one config; change for a new configuration. |
| `SEED` | 42 | 42 | Set Python/NumPy/PyTorch CPU and CUDA RNGs before loader/model construction. |
| `IMAGE_SIZE` | `[124, 1751]` | `[124, 1751]` | Output image tensor `[1,124,1751]`. |
| `TARGET_EPOCHS` | 400 | 400 | Total desired epochs across sessions, not extra epochs after resume. |
| `LEARNING_RATE` | `0.0005` | `0.0005` | Fixed RMSProp LR. No scheduler. |
| `PRECISION` | FP32 | FP32 | AMP disabled for these reproduction runs. |
| `RESUME` | `auto`, explicit checkpoint path, or `blank` | Same | Resume only if the saved run contract exactly matches current config; smoke/preflight weights are not full-run best checkpoints. |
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

## FWA fields

| Field | Contract |
|---|---|
| `M3_CHECKPOINT` | Required train-mode `best.pt` from OCR `VARIANT=M3`, with `use_ham=true` and `use_visual_context=true`. |
| `SEN_CHECKPOINT` | Required train-mode `best.pt` from the independent SEN notebook. This is an additional required input; M1/M2/M3 checkpoints alone are insufficient. |
| `SOURCE_COMPATIBILITY` | Require matching IAM dataset fingerprint and image size, exact M3 alphabet, SEN writer map, task/variant switches and strict state-dict load. Record both checkpoint SHA-256 values. |
| `STYLE_VARIANT` | Exactly `global` or `connection2_tau3`. Run the notebook separately for each variant. |
| `RUN_NAME` | Derived from the shared FWA prefix and selected style; each value writes to a separate directory and cannot resume the other variant. |
| `TRAIN_BATCH_SIZE` | 16, matching the author's IAM `train_FWA.py`. |
| `VALIDATION_BATCH_SIZE` | 4, matching the author's FWA validation loader. Use the same bounded batch for final evaluation. |
| `GPU_IDS` | `[0,1]`; both selected Kaggle GPUs must be visible or the FWA notebook fails before training. |
| `PARALLELISM` | `torch.nn.DataParallel`; global batches remain 16/4 and are split as 8/2 samples per GPU. Preflight records the observed shard sizes and verifies the train split is 8/8. |
| `NUM_WORKERS` | 4, matching the author IAM FWA DataLoader. |
| `STYLE` | `global` uses the SEN temporal mean only. `connection2_tau3` transforms global and local representations independently, then concatenates them, following paper Connection 2. The author IAM Bridge implements global style only. |
| `TAU` | Not applicable for `global`; exactly 3 for `connection2_tau3`. τ=3 is based on the paper's CASIA Table 5 result, not an IAM-specific published setting. The local path repeats boundary features and linearly aligns to CNN widths. |
| `ADAPTERS` | Three 32-channel biases injected at `b0_c1`, `b1_c1`, `b1_c2`. Global outputs broadcast as `[B,32,1,1]`; Connection 2 outputs align to widths 1751, 875, and 875. |
| `TRAINABLE_COMPONENTS` | M3 recognizer, SEN encoder and Bridge; SEN writer classifier remains frozen because it is unused by the CTC style path. |
| `CHECKPOINT_SELECTION` | Minimum validation1 CER, WER tie-break, earlier epoch on remaining ties. Lock best checkpoint after 400 total epochs; test is opt-in and only runs after lock. |
| `OUTPUT_PATH` | `/kaggle/working/weights/<RUN_NAME>/train/fwa/`; resume preserves model/optimizer/RNG/history and requires exact config plus source checkpoint hashes. |

## Required preflight output

Before `MODE=train`, print or persist:

- Python, PyTorch, CUDA, GPU IDs/names and total memory.
- Raw, `ok`, and final usable counts for each partition; writer counts and holdout exclusion IDs.
- Image tensor and model manifest, including OCR attention/fusion flags, SEN BatchNorm state, classifier dimensions and output shapes.
- Actual per-device batch size and peak allocated memory after one full paper-sized forward/backward/update.
- CTC feasibility, finite loss/gradients, and strict save/reload result.
- For FWA: strict M3/SEN input-checkpoint loads, matching fingerprints/writer map, selected style identity, branch-specific bias shapes, `[222,B,81]` joint logits, both GPU shards, and peak memory per device. DataParallel's per-GPU BatchNorm batch is 8 and is a runtime difference from the single-GPU source script.

If any required contract fails, do not start the 400-epoch run. Keep all smoke/preflight outputs separate from research result directories.
