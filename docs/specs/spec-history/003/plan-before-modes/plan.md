# Implementation Plan: Benchmark FAST IAM OCR Models

**Branch**: `[003-iam-ocr-benchmark]` | **Date**: 2026-11-29 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/003-iam-ocr-benchmark/spec.md`

## Summary

Create one standalone Kaggle notebook to evaluate the five trained variants M1, M2, M3, M4-global, and M4-local on one unchanged IAM test split. The benchmark will dispatch each checkpoint to the architecture and inference path used during its training, strict-load and preflight all five using synthetic images before accessing test data, then report corpus CER/WER, per-line predictions, checkpoint provenance, and comparable inference timing. It will not train, fine-tune, or select weights from test results.

## Technical Context

**Language/Version**: Python 3.13 in Kaggle runtime; project package targets Python 3.12+.

**Primary Dependencies**: PyTorch, NumPy, Pillow, scikit-image; reuse the versions available in the Kaggle runtime and record them in the benchmark result.

**Storage**: IAM data and selected M1/M2/M3/FWA checkpoints are read-only Kaggle inputs; benchmark outputs are written under `/kaggle/working` and downloaded from the kernel output.

**Testing**: Static notebook JSON/code-cell syntax validation, followed by model-by-model strict-load/synthetic-forward preflight and a complete IAM test benchmark in Kaggle. No local automated test suite is configured.

**Target Platform**: A private Kaggle notebook with the IAM dataset, five selected checkpoint inputs, and both Tesla T4 GPUs visible; use `torch.nn.DataParallel` with GPU IDs `[0,1]` for every model.

**Project Type**: One standalone research notebook plus feature-specific documentation and contracts.

**Performance Goals**: Complete inference over the audited 1,480 usable IAM test lines for all five models in one run; report elapsed model-forward time, average latency per line, and lines per second under the same batch/device protocol. Performance values are comparison measurements, not deployment guarantees.

**Constraints**: Preserve each training architecture and its exact variant flags; use input size 124×1751, IAM alphabet/order and CTC blank 0; no augmentation, language model, lexicon, test-based tuning, or checkpoint changes. Preflight all five checkpoints on synthetic input before loading test images/transcripts. Save results only when a model has processed the complete usable test split.

**Scale/Scope**: Five variants, one line-level IAM test split, at most 1,480 currently audited `ok` test records, and one notebook. No model retraining, paper reproduction claims, or dataset transformation.

## Constitution Check

The repository constitution file is an unfilled template and defines no active project-specific gate. The repository `AGENTS.md` instructions are the effective guidance:

- Keep local adaptations in the project notebook; do not modify `external/Fast-Writer-Adaptation/`.
- Use explicit checkpoint paths/configuration and record split, checkpoint, seed/provenance, and metrics.
- Select checkpoints on validation data and do not tune on test data.
- There is no configured test suite; use targeted notebook validation without claiming a missing command is required.

**Gate: PASS.** The design is a single notebook, preserves pretrained checkpoints, gates test access behind validation-selected and compatible checkpoint contracts, and does not add a framework or alter the external author source.

## Phase 0: Research Summary

See [research.md](research.md). Local notebook inspection resolved the main uncertainty: M1/M2/M3 share `OCRModel` but require different `use_ham` and `use_visual_context` flags; M4 is the separate `FWAJointModel`, whose Bridge differs between global-only and Connection 2/τ=3. CUDA timing must synchronize queued GPU work. No unresolved technical-context questions remain.

## Phase 1: Design & Contracts

- [Data model](data-model.md): benchmark configuration, selected checkpoints, test-line records, prediction records, and aggregate results.
- [Benchmark run contract](contracts/benchmark-run-config.md): five-way architecture/checkpoint dispatch, strict-load gates, preflight boundary, common evaluation protocol, outputs, and speed measurement settings.
- [Quickstart](quickstart.md): Kaggle input setup and a validation sequence that checks all model paths before reading IAM test data.

## Project Structure

### Documentation (this feature)

```text
specs/003-iam-ocr-benchmark/
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
├── contracts/
│   └── benchmark-run-config.md
└── tasks.md                         # generated later by $speckit-tasks
```

### Source Code

```text
notebook/
├── train-ocr.ipynb                   # source of M1/M2/M3 model definition and OCR checkpoint contract
├── train-fwa.ipynb                   # source of M4 recognizer/SEN/Bridge definitions and FWA checkpoint contract
└── benchmark-iam-ocr.ipynb           # new five-variant evaluation notebook
```

**Structure Decision**: Keep the benchmark as one local notebook under `notebook/`, using the current OCR/FWA notebooks as read-only architecture references. Do not refactor training notebooks or duplicate data/checkpoints into the repository.

## Implementation Decisions

1. Dispatch M1/M2/M3 to the exact `OCRModel(classes=81, use_ham=..., use_visual_context=...)` settings and dispatch M4-global/local to `FWAJointModel` with its corresponding style configuration. Do not use a plain M3 recognizer in place of the joint M4 model.
2. Resolve each checkpoint from an explicit config entry and validate manifest model identity, training completion, selected epoch/hash, alphabet, image size, blank index and style. Strict-load into a fresh matching model; do not silently rename/drop keys or use non-strict loading.
3. Wrap every model in a batch-first output adapter before `DataParallel`; each replica returns `[B,T,C]`, which gathers along dimension 0, then transpose gathered logits back to `[T,B,C]` for CTC decoding. Run preflight on a synthetic global batch of 16 images `[16,1,124,1751]`; verify observed shards `{0:8,1:8}`, finite `[222,16,81]` logits and valid CTC dimensions. For M4, inspect SEN sequence, Bridge/adapter shapes and the selected style (`global` or `connection2_tau3`, τ=3). Only then open test images/transcripts.
4. Evaluate sequentially with global batch size 16 (8 per T4) on GPU IDs `[0,1]`; require both GPUs and use `eval()` plus an inference-only context. For timing, run 10 warm-up batches followed by 3 full passes; synchronize both GPUs around measured intervals, and report per-model median elapsed time across passes, ms/line, and lines/second. Keep image file reads and preprocessing outside the model-forward timing interval. Include DataParallel scatter/gather overhead because it is part of the selected T4×2 evaluation setup; do not claim that using two GPUs is necessarily faster than one.
5. Use one shared IAM record list and one decoder/metric implementation. Accumulate character and word edit counts over the full corpus; save per-line predictions for independent re-aggregation. The test transcript is never used to decide whether one checkpoint is better.
6. Write a result only after each model has processed every currently usable test line. If any model fails strict load, preflight, or complete evaluation, record an explicit failure and do not emit a five-model completion summary.

## Complexity Tracking

No constitution violations. The notebook contains multiple model factories and batch-first wrappers because saved architectures and CTC output layouts differ; one forced architecture or gathering time-first logits on the wrong dimension would break strict checkpoint compatibility or corrupt batched predictions. Two-GPU inference adds scatter/gather overhead, which must be reflected in timing results.

## Post-Design Constitution Check

**Gate: PASS.** The design keeps each architecture matched to its training checkpoint, uses validation-selected models, isolates test evaluation, verifies both GPU shards before test access, records provenance, and leaves the author repository untouched. It adds one notebook and no new dependency.
