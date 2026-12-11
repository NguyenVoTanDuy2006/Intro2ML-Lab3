# Tasks: Benchmark Handwriting Collection with Five OCR Models

**Input**: Design documents in `specs/004-handwriting-collection-benchmark/`.
**Prerequisites**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md), [data-model.md](data-model.md), [contracts/](contracts/), [quickstart.md](quickstart.md).
**Organization**: Setup → shared foundation → US1 (P1) → US2 (P1) → US3 (P2) → cross-cutting validation.
**Tests**: The user/spec does not explicitly request a new automated test suite or TDD. Tasks include acceptance verification of parsing, metrics and modes; the test file suggested in plan.md is optional and is not a mandatory deliverable. No tests or GPU benchmark have been run by task generation.

## Format and paths

Every task uses `- [ ] Tnnn [P?] [USn?] Description with path`. Paths are relative to the repository root. `[P]` means different-file work with all prerequisite tasks complete; it does not authorize concurrent edits to the notebook. All notebook implementation tasks below are sequential because they touch one standalone artifact.

Notebook target: `notebook/benchmark-handwriting-collection.ipynb`. Source of architecture and checkpoint behavior: `notebook/benchmark-iam-ocr.ipynb`. Do not edit the source IAM notebook or training notebooks to implement this feature.

## Phase 1: Setup

**Purpose**: Prepare the standalone artifact without executing model/data work.

- [X] T001 Scaffold `notebook/benchmark-handwriting-collection.ipynb` using the installed Jupyter notebook experiment template helper, then arrange the same six-stage narrative as `notebook/benchmark-iam-ocr.ipynb`; clear outputs and execution counts and preserve standalone Kaggle execution.
- [X] T002 Copy the exact architecture definitions for M1/M2/M3/M4-global/M4-local from `notebook/benchmark-iam-ocr.ipynb` into `notebook/benchmark-handwriting-collection.ipynb`, preserving state keys, SEN/Bridge behavior and input conventions; record source notebook/cell hashes as reuse provenance.

## Phase 2: Foundational prerequisites

**Purpose**: Establish configuration, run isolation and failure semantics used by every story. Complete before user story implementation.

- [X] T003 Add a single configuration cell in `notebook/benchmark-handwriting-collection.ipynb` following `specs/004-handwriting-collection-benchmark/contracts/notebook-run-config.md`: default MODE preflight, exactly preflight/benchmark; storage auto/directory/zip; collection ref/root/locks; separate TRAINING_IAM_FINGERPRINT; checkpoint v13 paths/epochs/hashes; image size 124×1751, GPU IDs [0,1], batch 16, FP32, seed 42, workers 0 and unique run ID/output root. Preserve declared_version as nullable until actual Kaggle version is confirmed; never infer latest version.
- [X] T004 Implement reusable atomic JSON/CSV writers, run directory allocation and initial manifest in `notebook/benchmark-handwriting-collection.ipynb`; enforce the data-model constraint “A run directory must be absent or empty at allocation; never reuse an occupied ID” and record source/runtime/config provenance without accessing collection inputs at setup time.
- [X] T005 Implement the guarded entry point and failure context in `notebook/benchmark-handwriting-collection.ipynb`: reject invalid mode before model execution/collection access, track stage/variant/sample or batch keys/processed count, write incomplete manifest and failure_report.json on caught failure, and close active source/output handles plus GPU resources in finally. Use the data-model state transitions and write complete only after final reconciliation.

**Checkpoint**: Notebook definitions load without executing the entry point, and invalid configuration cannot start dataset evaluation.

## Phase 3: User Story 1 — Check five checkpoints (P1, MVP)

**Goal**: Run readiness checks without attaching the collection.
**Independent acceptance**: Only checkpoint inputs are attached; preflight strict-loads all five variants, verifies synthetic forwards and writes readiness artifacts without any collection discovery/read or accuracy CSVs. Benchmark always repeats these checks.

- [X] T006 [US1] Adapt checkpoint root resolution in `notebook/benchmark-handwriting-collection.ipynb` to accept an explicit root or exactly one known Kaggle candidate; reject multiple matching checkpoint roots. Carry over all five v13 path/epoch/hash pins and the M1 last-checkpoint hash unchanged from `notebook/benchmark-iam-ocr.ipynb`.
- [X] T007 [US1] Reuse strict checkpoint bundle/contract/selection/completion checks in `notebook/benchmark-handwriting-collection.ipynb`, preserving the IAM training fingerprint rather than substituting the evaluation collection lock; verify distinct global/local weights, style/tau, source M3/SEN hashes and validation-selected locked epochs. Fail before collection access if any metadata is missing or inconsistent.
- [X] T008 [US1] Preserve BatchFirstWrapper and DataParallel batch-axis gather in `notebook/benchmark-handwriting-collection.ipynb`; implement sequential eval/no-grad synthetic preflight for each variant with finite [16,222,81] outputs, observed 8/8 shards, finite synthetic CTC loss and matching M4 SEN/adapter shapes. Release each model/executor/tensors in finally; do not recalibrate BatchNorm or alter checkpoint buffers.
- [X] T009 [US1] Integrate preflight_report.json and the mode branch in `notebook/benchmark-handwriting-collection.ipynb`: preflight terminates as preflight_passed immediately after five fresh passes; benchmark proceeds only after those same fresh passes. No collection root discovery, manifest/metadata/archive reads or CER/WER output may occur in preflight mode.
- [X] T010 [US1] Verify mode routing and failure handling from definition cells of `notebook/benchmark-handwriting-collection.ipynb` using controlled stubs: assert preflight cannot call collection readers, benchmark repeats checks, invalid mode fails early and missing/hash-mismatched checkpoint cannot publish readiness/complete accuracy; document observed outcomes in `specs/004-handwriting-collection-benchmark/validation.md` without claiming a two-T4 runtime pass.

**Checkpoint**: US1 delivers an independently usable preflight notebook. Actual GPU acceptance is tracked in Phase 6, not assumed from stub verification.

## Phase 4: User Story 2 — Evaluate all eligible English samples (P1)

**Goal**: Audit every source row, exclude German text 6, and perform identical bounded-memory inference for five models.
**Independent acceptance**: The locked local snapshot produces 122,135 coverage decisions, 18,476 German exclusions, 2,615 unscorable rows and 101,044 eligible samples; parser/conversion checks run without GPUs. Inference consumes the exact same ordered list for all variants.

- [X] T011 [US2] Implement CollectionStore directory and ZIP readers in `notebook/benchmark-handwriting-collection.ipynb` with read_bytes/exists/open_image/inventory operations; resolve manifest-relative sources/... once, handle bounded wrapper discovery under the two known Kaggle mounts, and fail on multiple roots or conflicting representations unless explicitly selected. Enforce “representation (`directory` or `zip`)”, safe relative paths, no root-escaping symlinks, no duplicate ZIP member names and promptly closed image/member streams; keep ZIP ownership serial with workers 0.
- [X] T012 [US2] Implement collection byte-hash and content audit in `notebook/benchmark-handwriting-collection.ipynb` using exact locks from `specs/004-handwriting-collection-benchmark/contracts/collection-input.md`: manifest/metadata hashes, 123,741 referenced paths, sorted path-NUL-size-NUL-contentSHA-LF digest and separate source-readme/fold-list hashes. Reject changed snapshots before inference; metadata raw-archive provenance does not require raw ZIP files on Kaggle.
- [X] T013 [US2] Parse UTF-8-sig manifest and metadata in `notebook/benchmark-handwriting-collection.ipynb`; carry every declared SourceSample field and use sample_key = source_id + ':' + image_path. Enforce “unique key/path, safe relative paths, annotation existence and all four Washington memberships”; validate supported source/type/label format and fold values train/valid/test against pinned source split lists, preserving split metadata without duplicating samples by fold or annotation ID.
- [X] T014 [US2] Implement source-language mapping and coverage decision precedence in `notebook/benchmark-handwriting-collection.ipynb`: CVL code 6 excluded_german first (including pages/crops/words without umlauts), page/cropped unscorable_page next, known missing/multiple labels next, otherwise valid labeled line/word eligible. Preserve English codes 1/2/3/4/7/8 and accented proper names; malformed/unknown statuses/codes fail instead of creating new skip buckets. Reconcile counts 18,476 German, 2,588 non-German page/cropped, 27 missing-label lines and 101,044 eligible.
- [X] T015 [US2] Implement the complete 33-token washington-readable-v1 grammar/table in `notebook/benchmark-handwriting-collection.ipynb` from `specs/004-handwriting-collection-benchmark/contracts/reference-conversion.md`: split words by pipe and tokens by hyphen, preserve emitted hyphens, ordinals exactly, ſ, £, &, and G.W.; reject empty/unknown tokens with sample key. Keep CVL text verbatim and all OOV references; freeze policy JSON/hash before inference with documented editorial conventions and evidence.
- [X] T016 [US2] Build deterministic eligible records and immutable evaluation-list digest in `notebook/benchmark-handwriting-collection.ipynb`: preserve manifest order; digest compact Unicode JSON [sample_key,reference_text] records with LF; record language/raw reference/canonical reference/policy/OOV characters/group denominators. Decode every eligible image during audit then discard pixels; enforce “Empty/whitespace-only reference fails” and fail on any selected unreadable/missing image.
- [X] T017 [US2] Replace eager IAM batch construction with a serial generator in `notebook/benchmark-handwriting-collection.ipynb`, reading/preprocessing one batch at a time from either store; preserve grayscale/invert/downsize-only/aspect-ratio/124×1751/center-pad-value-1/no-augmentation behavior. Handle TIFF/PNG, close buffers, transfer only the current batch and retain the last partial batch without sampling, truncation or auto batch reduction.
- [X] T018 [US2] Implement verbatim canonical-reference scoring and constant-size overall/four-group integer accumulators in `notebook/benchmark-handwriting-collection.ipynb`; remove IAM delimiter replacement from the scoring stage, preserve Unicode/case/punctuation and whitespace WER, enforce “All error/count fields are nonnegative integers; reference denominators positive”, and compute 100×sum(errors)/sum(reference units) without clipping values above 100% or encoding real references as CTC targets.
- [X] T019 [US2] Integrate five sequential accuracy passes in `notebook/benchmark-handwriting-collection.ipynb`: instantiate one strict-loaded GPU model at a time, eval/no-grad with frozen normalization, recreate deterministic batch iteration per variant, validate finite output dimensions/decoded count, update model progress and ordered sample coverage digest, emit each prediction through a required sink callback interface (a controlled callback suffices for local verification; live CSV sink is implemented in US3), and release models/tensors in finally on failure or completion.
- [X] T020 [US2] Verify collection parsing/filtering/conversion/metric definitions from `notebook/benchmark-handwriting-collection.ipynb` against directory and small ZIP fixtures and the full local manifest: German without umlauts, retained accented English, all 33 tokens, source literal hyphen/long s, unknown token rejection, malformed/duplicate/traversal paths, image-byte mutation, tail batch, micro aggregation and >100% errors. Record commands/counts and any dependency limits in `specs/004-handwriting-collection-benchmark/validation.md`; execute full local audit where available, without claiming GPU inference.

**Checkpoint**: US2 audit/reference/metric and callback-driven evaluator definitions are independently verifiable on CPU with controlled execution. Live benchmark execution requires US3 sink/publication integration; no unbounded in-memory prediction list is permitted as an interim implementation.

## Phase 5: User Story 3 — Publish traceable accuracy artifacts (P2)

**Goal**: Stream predictions and publish complete metrics only after verified five-model coverage.
**Independent acceptance**: Controlled prediction fixtures can reproduce integer totals, all four groups and overall metrics, and can demonstrate refusal of duplicate/missing samples or interrupted publication without loading GPUs.

- [X] T021 [US3] Implement the per-run CSV streaming sink in `notebook/benchmark-handwriting-collection.ipynb`, writing predictions.csv.partial with all Prediction fields from data-model.md and UTF-8 quoted CSV. Keep counters and ordered key digests per model, not all prediction records in RAM; reset progress per variant and preserve split/fold/language/raw/canonical reference provenance. Connect T019 to this sink before running inference.
- [X] T022 [US3] Save coverage.csv, coverage_report.json, reference_policy.json and eligible_samples.csv in `notebook/benchmark-handwriting-collection.ipynb` before the first prediction, according to `specs/004-handwriting-collection-benchmark/contracts/benchmark-artifacts.md`; report every source row once, all exclusion reasons and OOV statistics, snapshot locks, four group denominators and the ordered eligible-list digest.
- [X] T023 [US3] Implement streamed prediction reconciliation in `notebook/benchmark-handwriting-collection.ipynb`: independently re-read staged CSV, require each model's exact ordered sample keys/references/count/digest to match the locked eligible list, recompute nonnegative integer errors/denominators and group totals, and reject missing/duplicate/reordered/altered references. Require 505,220 predictions on the locked snapshot before final publication.
- [X] T024 [US3] Publish predictions.csv, summary.csv (five overall rows) and summary_by_group.csv (twenty model/group rows) in `notebook/benchmark-handwriting-collection.ipynb` only after reconciliation; include exact contract columns and output hashes, then atomically write manifest complete last. On failure/interruption retain explicitly partial diagnostics, never advertise a complete comparison; final-file consumers must require manifest status complete.
- [X] T025 [US3] Add concise result display and methodological notes in `notebook/benchmark-handwriting-collection.ipynb`: locked IAM-to-collection transfer, German excluded, page/missing-label exclusions, declared historical token renderings, overlapping line/word content, no training/BatchNorm recalibration/checkpoint selection, and no claim of matching FAST paper protocol/results.
- [X] T026 [US3] Verify streaming/reconciliation/publication from `notebook/benchmark-handwriting-collection.ipynb` with controlled prediction fixtures: CSV quoting/Unicode, exact totals and 1e-10 percentage-point agreement, independent group totals, missing/duplicate/reordered sample failure, model exception, occupied run directory and interruption before final manifest. Record reproducible results in `specs/004-handwriting-collection-benchmark/validation.md`; do not count fixture metrics as experiment accuracy.

**Checkpoint**: All local functional paths and complete/incomplete artifact semantics are available; actual five-model execution remains a distinct acceptance task.

## Phase 6: Polish and cross-cutting acceptance

- [X] T027 [P] Document notebook inputs, two modes, explicit root/storage overrides, English filtering, token-policy choices, memory behavior and artifact interpretation in `notebook/README.md`, using `specs/004-handwriting-collection-benchmark/quickstart.md` and the four contracts as the reference; explain the dataset upload prerequisite without uploading/publishing anything.
- [X] T028 Review `notebook/benchmark-handwriting-collection.ipynb` top to bottom, validate notebook JSON and code-cell syntax, remove stale IAM evaluation constants/claims, confirm the source architecture/checkpoint pins still match and no unnecessary tensor cache or dependency replacement was introduced; clear execution outputs and record actual local checks in `specs/004-handwriting-collection-benchmark/validation.md`.
- [ ] T029 Execute the readiness scenario for `notebook/benchmark-handwriting-collection.ipynb` on two Kaggle T4s with only pinned checkpoint v13 attached; record actual runtime, all five 8/8 shard/output/style checks and no-collection-access preflight artifacts in `specs/004-handwriting-collection-benchmark/validation.md`. If runtime access is unavailable, leave this task unchecked with concrete evidence rather than treating local stubs as a pass; do not create/publish a Kaggle notebook without separate authorization.
- [ ] T030 Execute the full benchmark scenario for `notebook/benchmark-handwriting-collection.ipynb` after confirming the uploaded collection version and T029 success; verify 122,135 audit rows, 101,044 shared eligible samples, 505,220 predictions, five overall/twenty group rows, recomputed CER/WER and complete manifest. Record actual artifact location/version/hashes and GPU memory outcome in `specs/004-handwriting-collection-benchmark/validation.md`; leave unchecked if data/runtime unavailable, and do not substitute a small sample as completion.
- [X] T031 Reconcile completed implementation and observed validation with `specs/004-handwriting-collection-benchmark/quickstart.md` and `specs/004-handwriting-collection-benchmark/validation.md`; keep any unavailable Kaggle acceptance visibly pending, ensure no images/weights/large outputs are staged for commits, and record requirement-to-task coverage plus remaining limitations.

## Dependencies and execution order

```text
T001 → T002 → T003 → T004 → T005
                         ↓
             US1: T006 → T007 → T008 → T009 → T010
                         ↓
 US2: T011 → T012 → T013 → T014 → T015 → T016 → T017 → T018
                                                         ↓
                                              T019 → T020
                                                         ↓
             US3: T021 → T022 → T023 → T024 → T025 → T026
                                            ↓
                  T027 + T028 → T029 → T030 → T031
```

- Phase 2 blocks user-story work. US1 is independent of the collection and is the proposed MVP.
- US2 audit/reference/metric functions (T011–T018) are independently verifiable without GPU. The T019 evaluator accepts a sink callback and is locally verifiable with a controlled callback; live evaluation awaits US3 integration. No later implementation task is required to complete the callback-based definitions.
- US3 artifact/reconciliation functions are independently verifiable with controlled records after their data contracts are defined; final publication needs US2 full coverage. T022 must run before inference in notebook runtime even though its implementation phase is listed after the evaluator.
- Execute T023/T024 only after all preceding implementation prerequisites. Runtime always follows preflight → audit/artifact freeze → evaluation → reconciliation → complete.
- T027 can run alongside T028 after US3 implementation: different files, established contracts. T029 requires T027/T028; T030 requires actual dataset availability and successful T029. T031 is the final record reconciliation.
- No parallel marker is used for same-notebook edits. Local verification tasks share validation.md and run sequentially.

## Parallel execution examples by story

**US1**: After T009, a read-only reviewer can inspect the five locks in `notebook/benchmark-iam-ocr.ipynb` while the implementer performs T010 and writes validation.md. T006–T009 cannot run concurrently because all edit the new notebook.

**US2**: After T016, read-only review of CVL text-code counts in `data/newDataset/manifest.csv` and token inventory in WashingtonDB ground truth can occur in parallel; T017/T018 notebook edits remain sequential. Neither review modifies source data.

**US3**: After T026, T027 (`notebook/README.md`) and T028 (notebook review/validation record) may run in parallel. Artifact fixtures can be reviewed read-only while documentation is written. T021–T026 share one notebook and are not parallel edits.

These are scheduling opportunities, not an instruction to spawn agents automatically.

## Implementation strategy

1. Deliver Setup + Foundation + US1 as the readiness MVP. Demonstrate preflight mode without collection access and keep GPU acceptance separate from local stubs.
2. Add US2 readers, snapshot/language/reference audit and bounded batches. Introduce the minimal US3 sink before integrating accuracy so no eager prediction cache is needed.
3. Finish US3 reconciliation/metrics/atomic publication, validating with controlled records before expensive runtime work.
4. Complete documentation/local checks, then run the authorized Kaggle acceptance stages when the pinned inputs/runtime exist. Report implementation readiness separately from confirmed experimental results.
5. Check off a task only with its real deliverable/evidence. No automatic commits, pushes, Kaggle publication, dataset upload, retraining or resume functionality is included.

## Requirement traceability

| Requirements | Tasks |
| --- | --- |
| FR-001 notebook/flow reuse | T001–T002, T028 |
| FR-002–FR-003 five fixed architectures/checkpoints | T002, T006–T008 |
| FR-004 modes | T003, T005, T009–T010 |
| FR-005 runtime/batch/single pass | T008, T017, T019, T029–T030 |
| FR-006 input roots/representations | T011, T020 |
| FR-007 snapshot/full audit | T012–T014, T016, T022 |
| FR-008 German source filtering | T014, T020 |
| FR-009 shared full eligible list | T013–T016, T019, T023 |
| FR-010 unscorable images | T014, T022 |
| FR-011 Washington conversion | T015–T016, T020 |
| FR-012 OOV retention | T015–T016, T018, T020 |
| FR-013 preprocessing/decoding | T002, T017–T019, T028 |
| FR-014 metrics | T018, T023, T026, T030 |
| FR-015 summaries | T023–T024, T030 |
| FR-016 provenance/predictions | T004, T016, T021–T025 |
| FR-017 bounded memory/progress | T017, T019, T021, T028–T030 |
| FR-018 failure/complete coverage | T004–T005, T019, T023–T024, T026 |
| FR-019 interpretation/no adaptation | T007–T008, T025, T027–T028 |

## Notes

- Source language decisions and token renderings are fixed before viewing accuracy. Keep ſ/£/accented names even if the IAM classifier cannot emit them.
- The constitution remains an unfilled template; repository instructions and the existing plan/spec govern this work.
- No before_tasks/after_tasks hooks are registered (`.specify/extensions.yml` absent at generation time).
- Task generation creates this file only; no notebook implementation or benchmark execution is performed.
