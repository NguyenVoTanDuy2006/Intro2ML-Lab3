---
description: "Tasks for preflight/benchmark modes and accuracy-only IAM OCR evaluation"
---

# Tasks: Benchmark FAST IAM OCR Models — Run Modes

**Input**: Revised design documents in `specs/003-iam-ocr-benchmark/`, dated 2026-12-02.

**Prerequisites**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md), [data-model.md](data-model.md), [run contract](contracts/benchmark-run-config.md), [quickstart.md](quickstart.md).

**Scope**: Extend the existing `notebook/benchmark-iam-ocr.ipynb` with exactly `preflight` and `benchmark`. Preserve its five model definitions, v13 checkpoint validation, DataParallel and single-pass accuracy implementation. This list replaces the earlier completed tasks for initial notebook creation and timing; it describes remaining integration/review work, not a rewrite of existing model code. Earlier task history is backed up at `output/spec-history/003/plan-before-modes/tasks-before-modes.md`.

**Validation**: No new automated test suite is requested. Use static notebook checks and targeted in-memory orchestration probes to verify the explicit acceptance criteria, recording evidence without training, real IAM evaluation or GPU execution. Kaggle acceptance tasks T023–T024 are user-run and remain pending until actual evidence exists. Do not publish, schedule or start a Kaggle notebook as part of local implementation.

**Format**: `- [ ] Tnnn [P?] [USn?] Action with exact file path`. `[P]` is used only for independent files; all notebook edits are sequential. All tasks start unchecked for the revised scope.

## Phase 1: Setup

**Purpose**: Establish the existing notebook as the implementation baseline.

- [X] T001 Inspect configuration, preflight, evaluation and entry cells in `notebook/benchmark-iam-ocr.ipynb` against revised FR-014/FR-017 in `specs/003-iam-ocr-benchmark/spec.md`; identify existing helpers to reuse and record the baseline without altering model definitions or checkpoint pins.
- [X] T002 Back up the notebook before mode edits to `output/spec-history/003/mode-before-implementation/benchmark-iam-ocr.ipynb` and inspect `specs/003-iam-ocr-benchmark/quickstart.md` for the required success, failure and rerun scenarios; keep baseline checkpoints/data outside source changes.

## Phase 2: Foundational — Invocation Identity and Mode

**Purpose**: Shared configuration, lifecycle and diagnostics required by every story.

- [X] T003 Add `MODE = "preflight"  # preflight | benchmark` to the configuration cell of `notebook/benchmark-iam-ocr.ipynb`; capture the requested mode once per `run_benchmark()` call and enforce the data-model constraint "Exactly `preflight` or `benchmark`; default `preflight`" inside the guarded entry path before GPU/model work or IAM access. Unsupported values must record configuration failure without fallback.
- [X] T004 Move run-ID/directory allocation from configuration into the invocation path in `notebook/benchmark-iam-ocr.ipynb`; implement "Generated at entry when blank; explicit ID rejects a nonempty directory" with a unique mode-tagged ID per call, preserve existing directories on rejection, and reset stage, variant and completed-sample diagnostics before each call.
- [X] T005 Extend manifest, transition, return and failure handling in `notebook/benchmark-iam-ocr.ipynb` with the captured mode and fresh run identity; support `configured`, `runtime_validated`, `inputs_validated`, `all_models_preflighted`, `preflight_passed`, `evaluating`, `complete`, `incomplete`, and ensure failure cleanup only touches the current invocation's owned files. Reject occupied output IDs before any cleanup/write to those directories.

**Checkpoint**: Every invocation has an immutable requested mode, isolated output directory and fresh diagnostics; invalid modes never execute models or access IAM.

## Phase 3: User Story 1 — Validate Checkpoints and Stop at Preflight (Priority: P1, MVP)

**Goal**: Deliver a standalone readiness check for all five checkpoint variants without IAM access.

**Independent acceptance**: With runtime and checkpoint helpers instrumented, `preflight` invokes every synthetic model check, saves readiness artifacts, returns `preflight_passed`, and makes zero calls to IAM discovery, audit or preprocessing. The corresponding real two-T4 acceptance is T023.

- [X] T006 [US1] Reuse and verify the v13 source/evidence dispatch in `notebook/benchmark-iam-ocr.ipynb`: retain best paths/epochs/hashes for M1=192, M2=153, M3=222, M4-global=334 and M4-local=356; preserve metadata/best_selection checks, M1 pinned last.pt completion, M2/M3 manifests and M4 embedded locks. Persist validated checkpoint provenance in the manifest before synthetic forwards so later failures retain source identity.
- [X] T007 [US1] Route both modes through the existing strict-load and synthetic checks in `notebook/benchmark-iam-ocr.ipynb`; enforce synthetic `[16,1,124,1751]`, GPU IDs `[0,1]`, observed shards 8/8, finite `[222,16,81]` CTC logits/loss, M4-global adapters and M4-local Connection 2/tau=3 width-aligned adapters. Keep `eval()`/`torch.no_grad()` and sequential model lifetimes.
- [X] T008 [US1] Save `preflight_report.json` from `notebook/benchmark-iam-ocr.ipynb` immediately after all five checks pass, containing run ID, mode, `status=passed` and all per-model strict-load/logits/shard/loss/style reports; add its path and preflight evidence to `run_manifest.json`.
- [X] T009 [US1] Insert the `preflight` terminal branch in `notebook/benchmark-iam-ocr.ipynb` before `find_iam_root`, `audit_iam` and `make_test_batches`: save manifest `status=preflight_passed`, return mode/status/directory and print a readiness message. Enforce "Available only after benchmark audit; preflight records only the expected checkpoint contract fingerprint" and create no observed IAM data, metric CSVs or full benchmark completion message.
- [X] T010 [P] [US1] Align the preflight configuration and output instructions in `specs/003-iam-ocr-benchmark/quickstart.md` with the planned `MODE`, readiness report and default behavior, including the acceptance scenario with IAM detached; retain the implementation-pending statement until mode implementation is verified.

**Checkpoint**: US1 provides a useful readiness-only MVP; synthetic success is never labeled measured accuracy or a complete benchmark.

## Phase 4: User Story 2 — Evaluate Accuracy After Fresh Checks (Priority: P1)

**Goal**: Preserve full shared IAM evaluation behind the mode-aware readiness gate.

**Independent acceptance**: A controlled benchmark invocation repeats runtime/checkpoint/all-five preflight checks before IAM access, consumes the same ordered records for all variants and reports incomplete on an invalid row or short model coverage. Real 1,480-line accuracy acceptance is T024.

- [X] T011 [US2] Connect the `benchmark` continuation in `notebook/benchmark-iam-ocr.ipynb` after readiness report persistence; always rerun runtime/checkpoint/synthetic checks on each invocation and reject reuse of earlier passing reports as a bypass. Only this mode may call IAM discovery/audit/preprocessing.
- [X] T012 [US2] Review and preserve IAM audit/preprocessing in `notebook/benchmark-iam-ocr.ipynb`: require the fixed fingerprint and 1,480 `ok` test lines, shared grayscale 124×1751 input convention, no augmentation and no skipped/repaired invalid rows. Preserve the rule "Absent before audit; expected 1,480 and identical for every completed benchmark model" for observed test counts, and report the relevant line ID on row failures.
- [X] T013 [US2] Integrate the existing sequential accuracy loop in `notebook/benchmark-iam-ocr.ipynb` with the captured mode: one pass per model, CPU-staged batches transferred per forward, final eight-image batch retained, shared greedy CTC/blank 0, IAM `|` mapped to spaces, case/punctuation preserved, whitespace WER and `100 × total edit errors / total reference characters or words`. Verify no timing warm-up, repeated speed passes or timing fields remain.
- [X] T014 [P] [US2] Review `specs/003-iam-ocr-benchmark/contracts/benchmark-run-config.md` for the full benchmark boundary and negative scenarios: fresh checks per invocation, preflight without IAM, invalid mode rejection, final partial batch and current-run failure ownership; keep its interface names aligned with the plan.

**Checkpoint**: US2 preserves the evaluation protocol while making IAM access exclusive to `benchmark` after fresh checks.

## Phase 5: User Story 3 — Preserve Accuracy Evidence and Correct Completion (Priority: P2)

**Goal**: Produce unambiguous readiness, complete accuracy and incomplete artifacts that support recomputation.

**Independent acceptance**: Controlled complete output contains five summary rows and one prediction per model/line with recomputable CER/WER; failures produce mode-aware incomplete diagnostics and no partial comparison. A readiness-only run produces no accuracy artifacts.

- [X] T015 [US3] Preserve and connect the all-five completion gate in `notebook/benchmark-iam-ocr.ipynb` before CSV publication: identical ordered unique line IDs, each model's evaluated count equal to the audited test count, five summaries and five times the test-count predictions. Enforce "Complete only if every test line succeeded" and allow terminal `complete` only in `benchmark` mode.
- [X] T016 [US3] Finalize accuracy artifact serialization in `notebook/benchmark-iam-ocr.ipynb`: retain summary checkpoint epoch/hash, evaluated count, `cer_percent`/`wer_percent`, character/word errors and reference denominators; predictions retain line ID, variant, reference/hypothesis and counts. Save mode, v13 checkpoint provenance, runtime, preflight report, actual benchmark audit and output paths in the manifest, plus the M4-local group-extension note. Emit no speed columns.
- [X] T017 [US3] Complete both-mode failure behavior in `notebook/benchmark-iam-ocr.ipynb`: write `failure_report.json` and an incomplete manifest with requested mode, run ID, stage, variant where applicable, completed count, available line ID and traceback; retain a successfully written readiness report after later benchmark failure, and remove only this invocation's late partial metric CSVs.
- [X] T018 [P] [US3] Review field names, null/absent pre-audit fields, artifact schemas and state transitions in `specs/003-iam-ocr-benchmark/data-model.md` against the run contract; retain the distinct terminal states `preflight_passed` and benchmark-only `complete` and the corpus metric formulas.

**Checkpoint**: Readiness and accuracy completion are distinguishable from manifests/returns, and saved predictions are sufficient to recompute reported CER/WER.

## Phase 6: Polish, Local Validation and User-Run Acceptance

**Purpose**: Verify the revised interface and document the practical limits of local evidence.

- [X] T019 Update configuration/run/output markdown cells in `notebook/benchmark-iam-ocr.ipynb` and `specs/003-iam-ocr-benchmark/quickstart.md` to explain the two exact modes, default preflight, rerun steps, v13 inputs, fresh output directories and readiness-versus-accuracy results; remove the quickstart's implementation-pending wording only after the mode code is present and verified.
- [X] T020 Validate JSON structure and compile every code cell in `notebook/benchmark-iam-ocr.ipynb` without invoking its entry cell; inspect the diff against `output/spec-history/003/mode-before-implementation/benchmark-iam-ocr.ipynb` to confirm architecture definitions, checkpoint pins and metric policy remain intact, and record findings in `output/spec-history/003/mode-validation.md`.
- [X] T021 Run targeted in-memory orchestration probes on extracted entry helpers from `notebook/benchmark-iam-ocr.ipynb` using stubbed runtime/checkpoint/model/IAM operations and temporary output directories; record results in `output/spec-history/003/mode-validation.md`. Prove zero IAM calls for successful preflight and invalid mode, preflight failure before IAM, all-five reports, fresh validation when switching to benchmark, new IDs on repeated calls, stale diagnostic reset, and preservation of an occupied explicit directory.
- [X] T022 Extend the controlled artifact probes for `notebook/benchmark-iam-ocr.ipynb` and record evidence in `output/spec-history/003/mode-validation.md`: five summaries and complete prediction coverage, metric recomputation, incomplete row/coverage failures, and a failure injected after the first CSV write that removes only current-run partial metric outputs. Use fake records only and explicitly distinguish stub orchestration evidence from GPU/model accuracy validation.
- [ ] T023 Record user-run Kaggle `MODE="preflight"` acceptance for `notebook/benchmark-iam-ocr.ipynb` in `output/spec-history/003/kaggle-preflight-acceptance.md`: both T4s, all five real checkpoint strict loads, observed 8/8 shards, finite outputs and M4 adapters, `preflight_passed` and zero IAM access. This task requires a user-started GPU run; keep it pending rather than start a run automatically or substitute stub evidence.
- [ ] T024 Record user-run Kaggle `MODE="benchmark"` acceptance for `notebook/benchmark-iam-ocr.ipynb` in `output/spec-history/003/kaggle-benchmark-acceptance.md`: fresh checks followed by fixed IAM audit, exactly five complete summaries and 7,400 predictions for 1,480 shared test IDs, retained last batch, matching recomputed CER/WER and provenance. This task depends on T023 and requires a user-started run; keep it pending until actual outputs exist.

## Requirement Coverage

| Requirements | Tasks |
|---|---|
| FR-001–FR-005: five architectures and locked checkpoint identities | T001, T006–T007 |
| FR-006: synthetic checks and pre-test gate | T007–T009, T011, T021, T023 |
| FR-007–FR-011: IAM, preprocessing, decoder, metrics and no test tuning | T012–T013, T021–T022, T024 |
| FR-012–FR-013: auditable accuracy artifacts | T015–T018, T022, T024 |
| FR-014: both T4s, batch 16, CPU staging and one accuracy pass | T007, T013, T020, T023–T024 |
| FR-015–FR-016: complete coverage and M4-local result labeling | T015–T017, T022, T024 |
| FR-017: modes, readiness-only terminal state and revalidation | T003–T005, T008–T011, T017, T019–T024 |

## Dependencies & Execution Order

```text
T001 -> T002 -> T003 -> T004 -> T005
  -> US1 (T006 -> T007 -> T008 -> T009; T010 documentation)
  -> US2 (T011 -> T012 -> T013; T014 contract review)
  -> US3 (T015 -> T016 -> T017; T018 data-model review)
  -> T019 -> T020 -> T021 -> T022
  -> T023 user-run Kaggle preflight -> T024 user-run Kaggle benchmark
```

- Setup and Foundational phases block all stories.
- US1 can be implemented/validated without IAM and is the MVP.
- US2 depends on US1's fresh all-five gate; its controlled evaluation acceptance can run without artifact-publication changes from US3.
- US3 depends on US1 readiness evidence and US2 evaluation records. It can be checked with controlled records before any GPU acceptance.
- T010, T014 and T018 are independent documentation files and may be reviewed in parallel once foundational work is complete. Their final implementation alignment is consolidated in T019.
- All edits to the shared notebook are sequential; no `[P]` task edits that file.
- T023/T024 are external acceptance gates. They do not block completing local implementation and its probes, but they block claims that real two-T4 execution or full test accuracy has been verified.

## Parallel Execution Examples

- **US1**: T006–T009 modify the notebook sequentially while T010 reviews `specs/003-iam-ocr-benchmark/quickstart.md` against the fixed mode contract.
- **US2**: After US1, T011–T013 integrate benchmark execution while T014 reviews `specs/003-iam-ocr-benchmark/contracts/benchmark-run-config.md` without changing the notebook.
- **US3**: After US2, T015–T017 finalize notebook artifacts while T018 reviews `specs/003-iam-ocr-benchmark/data-model.md`.

These are scheduling opportunities, not instructions to spawn agents or run Kaggle jobs.

## Implementation Strategy

1. Complete T001–T005, then US1 for a readiness-only MVP with an independently checkable IAM boundary.
2. Add US2's full accuracy continuation and US3's trustworthy publication/failure semantics; reuse existing model/metric code.
3. Finish T019–T022 locally and report which checks used instrumented stubs. Keep GPU acceptance separate from local completion.
4. The user starts preflight on Kaggle, then benchmark; capture actual output evidence for T023/T024.

## Notes

- No new model architecture, DDP backend, smoke mode, train mode or timing benchmark is added.
- Retain checkpoint dataset v13 layout: `M1/`, `M2/`, `M3/`, `M4/global/`, `M4/local/`, and peer `SEN/`; joint M4 inference already includes SEN/Bridge weights.
- Follow `AGENTS.md` and the notebook skill when editing the notebook. Preserve unrelated workspace changes and the external author repository.
- Checked items from the superseded task list are not evidence that the new mode behavior or real GPU acceptance is complete.
