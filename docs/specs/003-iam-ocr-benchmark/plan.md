# Implementation Plan: Benchmark FAST IAM OCR Models

**Branch**: `[003-iam-ocr-benchmark]` | **Date**: 2026-12-02 | **Spec**: [spec.md](spec.md)

**Input**: Revised spec FR-017 and the accuracy-only scope confirmed on 2026-12-02.

## Summary

Extend the existing standalone notebook with exactly two selectable modes. `preflight` validates the runtime and five validation-selected checkpoints, executes synthetic forward checks, saves readiness artifacts, and stops before IAM discovery or reads. `benchmark` repeats those checks before evaluating the same full IAM test set for M1, M2, M3, M4-global and M4-local. Report corpus CER/WER and predictions with checkpoint provenance. Each model runs sequentially on two T4 GPUs using DataParallel, global batch 16 and CPU-staged input batches.

## Technical Context

**Language/Version**: Python 3.12+ project; use Kaggle's supplied Python/PyTorch runtime and record exact versions rather than require one unverified runtime version.

**Primary Dependencies**: Existing PyTorch, NumPy, Pillow and scikit-image imports. No new dependency for mode dispatch or reports.

**Storage**: Read-only `nvtd1796/iam-fast-fwa-checkpoints` v13 and IAM dataset `khangl123/iam-dataset`; per-run outputs under `/kaggle/working/benchmark/<benchmark_id>/`. Preflight requires only checkpoint inputs and both GPUs; IAM may be absent.

**Testing**: Static notebook JSON/code-cell syntax checks and targeted orchestrator checks with model/runtime stubs to prove the preflight access boundary, mode rejection, rerun isolation and failure outputs. Actual synthetic forwards and full accuracy acceptance require a user-started Kaggle run on two T4s; no GPU or training execution is part of planning.

**Target Platform**: Private Kaggle notebook, GPU IDs `[0,1]`, both Tesla T4 GPUs, `torch.nn.DataParallel` for all variants.

**Project Type**: Existing standalone research notebook and feature-specific documentation.

**Performance Goals**: Complete one accuracy evaluation per model on all 1,480 audited test lines. No latency/throughput target or measurement loop. Keep input batches on CPU until each forward and hold one model's GPU replicas at a time.

**Constraints**: Exactly `preflight` and `benchmark`; preserve checkpoint hashes, architecture dispatch, strict loading, image shape 124×1751, 81-class alphabet, blank 0 and decoder. No augmentation, test tuning, checkpoint changes, or training. Successful preflight must not discover IAM, parse test metadata, create test batches or publish CER/WER.

**Scale/Scope**: Four model families represented by five checkpoints. Synthetic batch `[16,1,124,1751]` for every model; full test has 92 batches of 16 plus a final batch of 8. Complete benchmark outputs contain five summary rows and 7,400 prediction rows for the expected 1,480 lines.

## Constitution Check

`.specify/memory/constitution.md` is an unfilled template with no active project-specific principles. Apply repository guidance from `AGENTS.md`, `docs/PLAN.md` and `docs/PAPER_CODE_AUDIT.md`:

- Keep adaptation in the notebook; preserve the external author source and training notebooks.
- Use explicit checkpoint selection and record source, epoch/hash, split, seed and CER/WER.
- Select on validation; reserve IAM test for final evaluation.
- Do not commit checkpoint/data assets or claim synthetic validation proves full accuracy.

**Pre-design gate: PASS.** This extends the existing evaluation interface without a new framework, dependency or training step. The spec deliberately fixes DataParallel and two T4s, overriding generic technology-neutral checklist preferences.

## Phase 0: Research Summary

[research.md](research.md) resolves the mode branch, readiness status, fresh run identity, v13 evidence layout and accuracy-only scope from the revised spec and current notebook. A read-only implementation review confirmed the shared preflight path is reusable; no technical clarification remains.

## Phase 1: Design & Contracts

- [Data model](data-model.md): modes, per-run identity, readiness artifacts, state transitions and full accuracy results.
- [Run contract](contracts/benchmark-run-config.md): accepted configuration, zero-IAM preflight boundary, v13 checkpoint evidence, errors and artifact schema.
- [Quickstart](quickstart.md): configuration and acceptance scenarios for both modes, failures and reruns.

## Project Structure

```text
specs/003-iam-ocr-benchmark/
├── spec.md
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── contracts/benchmark-run-config.md
└── tasks.md

notebook/
├── train-ocr.ipynb             # read-only architecture reference
├── train-fwa.ipynb             # read-only architecture reference
└── benchmark-iam-ocr.ipynb     # mode configuration and shared orchestrator
```

## Implementation Decisions

1. Add `MODE = "preflight"  # preflight | benchmark` in the configuration cell, matching the training notebooks' discoverable selector. The default is a readiness check. Validate exact values at entry, before any runtime/model work or IAM discovery; invalid values enter the guarded failure path without fallback.
2. Keep one orchestrator, `run_benchmark()`, with one shared validation path. Reset diagnostic globals, capture the requested mode and allocate a fresh run directory at each call. A blank `BENCHMARK_ID` generates a mode-tagged unique ID per invocation; a supplied ID rejects an existing nonempty directory without overwriting it.
3. Retain explicit v13 checkpoint tuples and safe CPU loads. Validate M1/M2/M3 selection evidence and M4 embedded checkpoint locks. Record checkpoint provenance immediately after validation so failures in synthetic preflight retain input identity.
4. Reuse strict architecture dispatch and synthetic global batch 16. DataParallel wrappers return `[B,T,C]` per replica, gather on the batch axis, then expose `[222,16,81]` CTC logits. Check observed shards 8/8, finite logits/CTC loss and M4 style/adapter shapes. Use `eval()` and `torch.no_grad()` as the existing DP recurrent path requires.
5. Immediately after all five synthetic checks pass, persist `preflight_report.json` and checkpoint/runtime evidence. In mode `preflight`, set terminal status `preflight_passed`, save `run_manifest.json`, print a readiness message and return. This branch must precede `find_iam_root`, `audit_iam` and `make_test_batches`.
6. In mode `benchmark`, always execute the same checks afresh, then audit IAM, verify fingerprint/count, preprocess shared CPU batches and evaluate models sequentially. Preserve one accuracy pass/model, greedy CTC and corpus edit counts; no timing loop or timing fields.
7. Emit summary/prediction CSVs only after every variant covers the same full test line-ID set. Save `complete` only for a full benchmark. Both modes save `mode` in manifests, return values and failures. A failed run saves `incomplete` plus stage/variant/line/error diagnostics and removes only its own late partial CSVs.
8. Validate orchestration using temporary outputs and instrumented stubs without running training or consuming GPU quota. Real two-T4 validation remains a separate user-started acceptance run. Regenerate the existing `tasks.md` against this plan before implementation; its checked tasks describe the earlier timing-based scope.

## Complexity Tracking

One enum-like selector and an early return in a shared orchestrator suffice. Fresh per-call identity prevents accidental deletion or overwrite when moving from preflight to benchmark. Separate `preflight_passed` and `complete` prevent synthetic readiness from being interpreted as a measured accuracy result. No additional execution backend or training mode is introduced.

## Post-Design Constitution Check

**Gate: PASS.** Both modes preserve validation-selected architecture/weights, isolate IAM access behind all five preflights and record provenance. The preflight branch requires no IAM attachment and the benchmark branch retains the common split/metric contract. Actual notebook implementation and two-T4 acceptance are pending.
