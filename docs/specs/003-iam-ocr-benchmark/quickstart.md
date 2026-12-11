# Quickstart: Two-Mode IAM OCR Benchmark

The notebook now implements the two-mode interface from revised spec 003. Local static checks and controlled orchestration probes cover the mode boundary and artifact behavior; actual two-T4 Kaggle acceptance remains pending and must be run by the user.

## Prerequisites

- Private Kaggle notebook with both Tesla T4 GPUs visible.
- Checkpoint dataset `nvtd1796/iam-fast-fwa-checkpoints` v13 attached and accessible by the running account.
- For `benchmark`, also attach IAM dataset `khangl123/iam-dataset` with the established line images, annotation and split lists.
- Sufficient account GPU quota. Use account-authorized access to the checkpoint input.

## Configure Inputs and Mode

In the first code/configuration cell choose one value:

```python
MODE = "preflight"  # preflight | benchmark
```

- Keep the five pinned `MODEL_INPUTS` tuples and hashes from v13. Each tuple is `(relative_best_path, selected_epoch, sha256)`; paths and evidence layout are in the [run contract](contracts/benchmark-run-config.md).
- `CHECKPOINT_ROOT`: leave blank for Kaggle mount discovery or set the checkpoint dataset root explicitly.
- `IAM_ROOT`: leave blank for discovery of a single valid IAM input, or specify its root; only benchmark reads it.
- Keep `EXPECTED_DATASET_FINGERPRINT` at `9468ac21e717d4d3e8252bbb952c8d49afcfb98fcd46215ff3e5a9b89106613e` and `EXPECTED_TEST_OK_COUNT=1480`. A mismatch is a failure to investigate, not a reason to change the protocol from test observations.
- Keep GPU IDs `[0,1]`, batch 16 and image shape 124×1751.
- `OUTPUT_ROOT` defaults to `/kaggle/working/benchmark`. Leave `BENCHMARK_ID` blank for a fresh ID per invocation; explicit IDs must point to empty/new directories.

M1–M3 use their selection evidence; both M4 locks are embedded in run manifests. No extra standalone checkpoint lock or separate SEN weight input is needed.

## Run Preflight

1. Set `MODE="preflight"` and run the notebook from the configuration cell.
2. Confirm runtime validation, strict loading and synthetic checks for M1, M2, M3, M4-global and M4-local.
3. Confirm each model reports shard sizes 8/8 and finite CTC logits `[222,16,81]`, with M4 style/adapter checks.
4. Confirm terminal status `preflight_passed`, `mode="preflight"`, and saved `preflight_report.json` plus `run_manifest.json`.
5. Confirm no IAM discovery/audit/preprocessing, no `summary.csv`/`predictions.csv`, and no CER/WER or full benchmark completion message. IAM may be detached for this acceptance scenario.

Preflight success establishes synthetic readiness; it does not establish test coverage or measured accuracy.

## Run Full Accuracy Benchmark

1. Attach IAM, set `MODE="benchmark"`, and rerun configuration plus execution cells (or Run All).
2. Confirm a new output directory and fresh runtime/checkpoint/synthetic validation even after a prior passing preflight.
3. Confirm the IAM fingerprint and 1,480 `ok` test lines match the fixed protocol.
4. Confirm all five models process the same ordered full test set using one accuracy pass each, including the last eight-image batch.
5. Confirm terminal status `complete`, `mode="benchmark"`, five summary rows and 7,400 prediction rows.

Inputs stay on CPU until each batch forward. Outputs contain CER/WER, counts and checkpoint provenance. There is no speed measurement step.

## Output Review

Under `/kaggle/working/benchmark/<benchmark_id>/`:

| Outcome | Expected artifacts |
|---|---|
| Successful preflight | `preflight_report.json`, `run_manifest.json` ending `preflight_passed` |
| Complete benchmark | Preflight report, `summary.csv`, `predictions.csv`, `run_manifest.json` ending `complete` |
| Failure in either mode | `failure_report.json`, `run_manifest.json` ending `incomplete`; readiness report may exist if synthetic checks passed before a later benchmark failure |

Recompute corpus CER/WER percentages from summed prediction edit counts and reference lengths; compare with the five summary rows. Preserve case/punctuation, map IAM `|` to spaces, tokenize words on whitespace and use shared greedy CTC. Label M4-local as the group's IAM Connection 2/τ=3 extension.

## Negative and Rerun Scenarios

- Unsupported `MODE` (for example `smoke` or `train`): configuration failure before runtime/model work or IAM access; no fallback benchmark.
- Missing/mismatched checkpoint, unsupported runtime or failed synthetic forward: incomplete diagnostics identify stage/variant and no IAM access occurs.
- Preflight without IAM attached: readiness can succeed; no attempt to discover/read IAM is permitted.
- Missing/unreadable `ok` image, invalid transcript or fingerprint/count mismatch in benchmark: incomplete report, line ID when applicable, and no complete comparison CSVs. Do not skip/repair rows.
- Rerun the entry cell or switch mode: a blank ID creates a new directory with fresh diagnostic state; prior results remain intact. Reusing an explicit nonempty directory is refused before execution.

Before implementation completion, use instrumented orchestration checks to prove that IAM functions are never called in preflight or invalid-mode paths, and that benchmark revalidates and obeys the all-five completion gate. GPU acceptance runs are started separately by the user.
