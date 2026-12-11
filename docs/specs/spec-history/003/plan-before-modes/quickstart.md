# Quickstart: Benchmark M1, M2, M3, M4-global and M4-local

This guide validates the benchmark notebook using the existing Kaggle IAM inputs and completed training checkpoints. It does not retrain or modify model weights.

## Prerequisites

- IAM dataset input with the established line images, annotation file and train/validation/test split lists.
- Validation-selected and locked best checkpoints for M1, M2 and M3.
- Completed and locked `best.pt` plus manifests for both FWA runs: global-only and Connection 2/τ=3.
- Kaggle runtime with both Tesla T4 GPUs visible for the shared inference protocol.
- All checkpoint and IAM inputs attached to the benchmark notebook as read-only inputs.

## Configure Inputs

Attach the IAM dataset and each selected run's checkpoint, `run_manifest.json`, and `checkpoint_lock.json` to the Kaggle notebook. In the configuration cell, fill:

- `IAM_ROOT`: IAM directory, or leave empty for automatic discovery when exactly one IAM input is attached.
- `MODEL_INPUTS["M1"]`, `MODEL_INPUTS["M2"]`, `MODEL_INPUTS["M3"]`, `MODEL_INPUTS["M4-global"]`, and `MODEL_INPUTS["M4-local"]`: each entry requires `checkpoint`, `run_manifest`, `checkpoint_lock`, `sha256`, and `selected_epoch`.
- `EXPECTED_DATASET_FINGERPRINT` and `EXPECTED_TEST_OK_COUNT`: current defaults are `9468ac21e717d4d3e8252bbb952c8d49afcfb98fcd46215ff3e5a9b89106613e` and `1480`; only update them after independently confirming the intended IAM source/split.
- `OUTPUT_ROOT`: defaults to `/kaggle/working/benchmark`; `BENCHMARK_ID` may stay blank to create a unique output directory.

Keep each variant mapped to its own explicit checkpoint. Do not use a latest-checkpoint glob. M1–M3 require the validation-selected lock emitted by the OCR training flow; M4 locks must report `target_epochs_reached` and the matching style variant.

## Validate Before Test Access

Run the notebook from the first cell. It validates the two-T4 runtime and all checkpoint metadata, strict-loads each model, and runs all five synthetic preflights before opening IAM test records. It must:

- After checkpoint preflight, confirm IAM split fingerprint and usable test count.
- Strict-load M1 with HAM/fusion disabled; M2 with HAM enabled and fusion disabled; M3 with both enabled.
- Strict-load each joint FWA checkpoint using its corresponding Bridge variant.
- Run a synthetic global batch of 16 images through each model; verify DataParallel shards 8/8 and gathers finite `[222,16,81]` logits.
- Verify per-replica logits are converted to batch-first before DataParallel gathers them, then restored to CTC `[T,B,C]` order afterward.
- For M4-global, verify the SEN sequence and three broadcast global adapters. For M4-local, verify Connection 2, `tau=3`, and its three width-aligned adapters.
- Stop before discovering or reading IAM test records if any checkpoint or model preflight fails.

## Run the Benchmark

After all five preflights pass, the final notebook cell audits/preprocesses the test set, evaluates each model, and measures timing. Use the same IAM `ok` test lines, global batch size 16 (8 per GPU), greedy CTC decoder and both T4 GPUs for each model. Timing uses the shared warm-up/repeat protocol in [benchmark-run-config.md](contracts/benchmark-run-config.md); it includes DataParallel overhead and synchronizes both devices.

## Expected Outputs

For a complete run:

- Exactly five summary rows, one per variant.
- The same number of unique test line IDs for every model (currently expected to be 1,480 after `ok` filtering; runtime audit is authoritative).
- Corpus CER/WER percentages on a 0–100 scale, their error numerators/denominators, plus latency/throughput under the shared timing protocol.
- One prediction record per model and test line, allowing CER/WER to be recomputed.
- A run manifest identifying checkpoint hashes, selected epochs, model contracts, IAM fingerprint and runtime.

Outputs are written under `/kaggle/working/benchmark/<benchmark_id>/`. A complete run writes `summary.csv`, `predictions.csv`, and `run_manifest.json`. An incomplete run writes `failure_report.json` and an incomplete `run_manifest.json`; it does not publish a partial summary as a complete five-model benchmark.

If an `ok` test row has a missing/unreadable image, missing transcript, or character outside the model alphabet, stop the run as incomplete and record the line ID/error; do not silently omit or repair the row. Metric text handling preserves case and punctuation, maps `|` to spaces, and splits WER tokens on whitespace.

## Completion Review

Before reporting results, confirm that:

1. All five checkpoint hashes match their validation selection/lock records.
2. All five models passed strict load and synthetic preflight before test access.
3. Every model evaluated the same complete test line-ID set.
4. Aggregate CER/WER can be recomputed from the saved predictions.
5. M4-local is labeled as the IAM Connection 2/τ=3 variant, not presented as a directly reported FAST IAM result.
