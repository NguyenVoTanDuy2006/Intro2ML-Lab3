# Quickstart: IAM FWA Style Variants

This guide describes how to validate the two configurations after the notebook implementation is complete. No local Kaggle execution is performed by the planning command.

## Prerequisites

1. Use Kaggle Notebooks with both Tesla T4 devices visible as GPU 0 and GPU 1.
2. Attach the audited IAM dataset and the selected M3 and SEN notebook outputs as inputs.
3. Set `IAM_ROOT`, `M3_CHECKPOINT`, and `SEN_CHECKPOINT` to those attached input paths.
4. Keep the shared settings in [fwa-run-config.md](contracts/fwa-run-config.md): seed 42, train batch 16, validation batch 4, RMSProp 0.0005, CTC sum reduction, and 400 total target epochs.

## Validate Both Style Variants

For each value below, start with a separate run identity and preserve the same source checkpoints and shared settings.

| Run | `STYLE_VARIANT` | Expected bridge behavior |
|---|---|---|
| Global baseline | `global` | Temporal-mean style; three broadcast `[B,32,1,1]` biases. |
| Paper-inspired local | `connection2_tau3` | Independently transform global and triplet-local style, concatenate, then align three adapters to widths 1751/875/875. |

With the default prefix, outputs are isolated under `/kaggle/working/weights/iam_fwa_m3_sen_dp2_global/train/fwa/` and `/kaggle/working/weights/iam_fwa_m3_sen_dp2_connection2_tau3/train/fwa/`.

1. Set `MODE="smoke"`; run all notebook cells. Confirm imports, IAM discovery, source checkpoint validation, logits `[222,B,81]`, finite loss/gradients, and variant-specific output shapes on a small batch.
2. Set `MODE="preflight"`; use one complete global batch of 16 (8 on each GPU). Confirm the reported shard map is `{"0": 8, "1": 8}`, strict source loads, CTC feasibility, finite backward pass, selected-variant state roundtrip, and per-GPU peak memory. For global-only, all biases must broadcast at width 1. For Connection 2, bias widths must be 1751, 875, and 875.
3. Inspect each `run_manifest.json` and verify the style name, local τ where applicable, dataset fingerprint, source checkpoint hashes, batch sizes, and optimizer settings. Confirm paths differ across the two runs.
4. Only after both preflights pass, set `MODE="train"` and resume each variant independently until it reaches 400 total epochs. Keep `RESUME="auto"` for later Kaggle sessions and attach that run's prior output as an input.
5. Check `history.json` contains every completed epoch's train/validation losses and validation1 CER/WER. Select the best checkpoint by validation1 CER, WER tie-break, then earliest epoch; lock it before test.
6. Enable `RUN_FINAL_TEST=True` only after that variant's checkpoint lock exists. Test each locked checkpoint once and do not change the run based on test metrics.

## Interpretation

The global run follows the author IAM code's global Bridge. The Connection 2 run adds the paper's local path; the paper's τ=3 ablation is reported for CASIA, not as an IAM-specific hyperparameter. Compare both outputs as controlled variants, but do not claim exact numerical reproduction until both full runs and final evaluations finish.

Both runs use `torch.nn.DataParallel` with global batch 16 and validation batch 4. The model emits time-first CTC logits internally, so the notebook's wrapper transposes to batch-first for multi-GPU gathering and restores `[T,B,C]` before loss/decoding. The per-GPU train batch is 8, so BatchNorm statistics can differ from the author's single-GPU batch-16 script; the Kaggle preflight verifies device usage and records this topology.
