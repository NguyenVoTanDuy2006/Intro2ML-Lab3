# Spec 003 Local Mode Validation

Date: 2026-12-02
Notebook: `notebook/benchmark-iam-ocr.ipynb`

## Baseline and changes

- Inspected the existing configuration, checkpoint/preflight helpers, IAM helpers, metric helpers, output writer and automatic entry call before editing.
- Saved the pre-edit notebook at `output/spec003-mode-before-implementation/benchmark-iam-ocr.ipynb` (SHA-256 `c7068929baf5ed3bd88b669f77cfeeafe09eb37ffe81b9a3c2ed8fe5873e5e2a`).
- Added the default `MODE="preflight"`, per-invocation mode-tagged output identity, guarded mode validation, checkpoint provenance before synthetic forwards, a persisted readiness report and a pre-IAM terminal branch.
- Updated notebook guidance and `specs/003-iam-ocr-benchmark/quickstart.md`. Reviewed the run contract and data model against the implemented field names and states.

## Static notebook checks (T020)

- Notebook JSON parses as nbformat 4.5 with 12 ordered cells; all 6 code cells compile without execution.
- Architecture definitions, checkpoint validation, IAM audit/preprocessing and metric code cells are byte-for-byte unchanged from the backup.
- All five v13 selected epochs and SHA-256 pins remain unchanged.
- The mode guard occurs before runtime/model validation; the preflight report and early return occur before IAM discovery.
- No timing warm-up, latency, throughput or timing-loop implementation remains. Modified code cells have cleared stale outputs.

## Orchestration probes (T021)

Executed extracted entry functions with stubbed runtime, checkpoint, synthetic preflight and IAM operations in temporary directories:

- Successful preflight writes `preflight_report.json` and `run_manifest.json`, contains all five reports, has no observed dataset audit, and makes zero IAM discovery/audit/batch/evaluation calls.
- Unsupported mode and failed synthetic preflight produce incomplete diagnostics before any IAM call; the failure identifies the mode/stage or failing variant.
- A preflight-to-benchmark mode switch runs runtime, checkpoint validation and all five preflights again. Only benchmark invokes IAM stubs.
- Repeated invocations use distinct IDs and reset stale stage, variant and sample counters.
- A nonempty explicit output directory is refused and its sentinel file is unchanged.

## Artifact probes (T022)

Used fake two-line records and stubbed model outputs; these checks validate serialization and orchestration only:

- A controlled complete benchmark writes five summary rows and ten predictions with identical ordered line IDs for every model. Recomputed CER/WER and error/denominator totals match each summary.
- A line scoring error and short model coverage both yield incomplete reports, retain the readiness report, and publish no metric CSVs.
- An injected failure after writing the first CSV removes the partial summary CSV, retains `preflight_report.json`, and preserves an unrelated artifact in the current run directory.

## Not verified here

No real checkpoint forward, Kaggle GPU run, IAM audit or 1,480-line accuracy evaluation was executed. T023 and T024 remain pending for user-started Kaggle preflight and benchmark runs. Stub evidence does not establish T4 memory behavior, 8/8 runtime sharding, or measured CER/WER.
