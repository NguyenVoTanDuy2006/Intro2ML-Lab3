# FWA Notebook Run Configuration Contract

This is the user-facing configuration contract for `notebook/train-fwa.ipynb`. Run the notebook separately for each style value. Common fields must stay identical across the pair of comparison runs; only the style method is intended to differ.

## Required Inputs and Shared Fields

| Setting | Contract |
|---|---|
| `MODE` | `smoke`, `preflight`, or `train`. Smoke is a small pipeline check; preflight uses a full training batch; neither is a paper result. |
| `IAM_ROOT` | Root of the attached IAM dataset containing line images, metadata, and split lists. Missing or incomplete inputs fail before training. |
| `M3_CHECKPOINT` | Selected train-mode `best.pt` from OCR M3 with HAM and visual/context fusion enabled. |
| `SEN_CHECKPOINT` | Selected train-mode `best.pt` from the independent SEN notebook. |
| `STYLE_VARIANT` | Exactly `global` or `connection2_tau3`. |
| `RUN_NAME` | Derived from the shared experiment prefix and `STYLE_VARIANT`; each value resolves to a distinct run directory. |
| `SEED` | `42`; identical for both variants. |
| `IMAGE_SIZE` | `[124, 1751]`. |
| `TRAIN_BATCH_SIZE` | `16`, matching the author's IAM `train_FWA.py`. |
| `VALIDATION_BATCH_SIZE` | `4`, matching the author's FWA validation loader. Final test uses batch 4 as well. |
| `GPU_IDS` | `[0, 1]`; both selected Kaggle T4 GPUs are required, and the notebook fails if either is unavailable. |
| `PARALLELISM` | `torch.nn.DataParallel`; global train batch 16 is split evenly as 8 samples per GPU, and validation batch 4 as 2 per GPU. The wrapper gathers batch-first logits before restoring CTC `[T,B,C]` order. |
| `LEARNING_RATE` | `0.0005`, RMSProp defaults for remaining optimizer fields. |
| `TARGET_EPOCHS` | `400` total epochs across all resumed sessions. |
| `NUM_WORKERS` | `4`, matching the author's FWA loader. |
| `CTC` | Blank index 0, 81 output classes, `reduction="sum"`, no language model or lexicon. |
| `AUGMENTATION` | Keep the existing FWA notebook's train-only augmentation and preprocessing identical across both variants; validation/test are unaugmented. |
| `RESUME` | `auto`, `blank`, or a `last.pt` path. Resume only when the complete run contract and both source hashes match. |
| `RUN_FINAL_TEST` | `False` by default; enable only when the validation-selected checkpoint has been locked. |

## Style-Specific Contract

| Setting | `global` | `connection2_tau3` |
|---|---|---|
| Global style | Temporal mean of SEN sequence `[T,B,256]`, yielding `[B,256]`. | Same global representation. |
| Local style | Not constructed. | Triplets `[h(t−3),h(t),h(t+3)]`, each 768D, with nearest-boundary replication. |
| Transformation | Global `256→256→128`; three adapters `128→32`. | Global `256→256→128` and local `768→256→128` independently; concatenate to 256D; three adapters `256→32`. |
| Adaptation outputs | Three broadcast biases `[B,32,1,1]`. | Three width-aligned biases `[B,32,1,W]` for widths 1751, 875, 875. |
| `TAU` | Not applicable; run contract stores null. | Exactly `3`; any other value fails configuration validation. |
| Provenance | Mirrors the author IAM global-only Bridge. | Paper Connection 2 extension; τ=3 is based on CASIA Table 5 and is not an IAM-specific published setting. |

## Run Outputs and Selection

- Save variant-specific `best.pt`, `last.pt`, `history.json`, `run_manifest.json`, and preflight artifacts under `/kaggle/working/weights/<RUN_NAME>/`.
- Record both GPU IDs, names, memory, observed per-device batch shards, and peak allocated memory per GPU. DataParallel uses local BatchNorm batches of 8; this is a multi-GPU implementation detail and may differ from the author's single-GPU BatchNorm statistics.
- Save model, optimizer, epoch/history, RNG state, style variant, dataset fingerprint, source checkpoint hashes, and all immutable settings in resumable `last.pt`.
- Select `best.pt` by lowest validation1 CER; use validation1 WER, then earlier epoch, as tie breakers.
- Lock the selected checkpoint with SHA-256 before final test evaluation. Never use test metrics for model selection.
- Reject checkpoints whose architecture or run contract belongs to the other style variant.

## Preflight Acceptance

For each style variant, verify strict M3/SEN checkpoint loading, logits `[222,B,81]`, CTC feasibility, finite loss/gradients, the expected style-specific adapter shapes, strict save/reload with the same variant, and peak memory logging on both GPUs. Preflight must use a complete global training batch of 16 and report the expected 8/8 device split.
