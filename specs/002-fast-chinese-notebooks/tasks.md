---
description: "Dependency-ordered implementation tasks for FAST Chinese notebooks and Kaggle source release"
---

# Tasks: FAST Chinese notebooks and Kaggle source release

**Input**: Design documents in `specs/002-fast-chinese-notebooks/` and the source specification in `docs/chinese/FAST_Chinese_Reproduction_spec.md`.

**Prerequisites**: `plan.md`, `spec.md`, `research.md`, `data-model.md`, `contracts/notebook-run.md`, and `quickstart.md`.

**Tests**: Required by spec FR-013 and quickstart. Each story writes and runs its failing tests before the corresponding implementation.

**Organization**: US1–US7 cover P1/P2 deliverables; US8 is the P3 optional writer-code comparison. The Kaggle release contains only implemented notebooks and source.

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Establish the package, dependency groups, and configuration locations.

- [X] T001 Create `src/lab3/chinese/{data,hmm,models,training,evaluation}` and `tests/chinese` package directories with `__init__.py` files; add `data/` and `artifacts/chinese/` to `.gitignore`.
- [X] T002 Add the `chinese-notebooks` optional dependency group and package configuration in `pyproject.toml`.
- [X] T003 Create `configs/chinese/smoke.toml`, `configs/chinese/preflight.toml`, `configs/chinese/pilot.toml`, `configs/chinese/full.toml`, and `configs/chinese/README.md` with explicit stage, seed, path, device, and resource-budget fields.
- [X] T004 Generate and check in `uv.lock` from the updated `pyproject.toml`, keeping Kaggle-provided PyTorch/CUDA compatibility documented in `configs/chinese/README.md`.

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Implement shared configuration, provenance, runtime checks, and artifact contracts before stage-specific code.

- [X] T005 [P] Write failing config validation and environment-override tests in `tests/chinese/test_config.py`.
- [X] T006 [P] Write failing run-manifest, hash, and atomic-artifact tests in `tests/chinese/test_artifacts.py`.
- [X] T007 [P] Write failing runtime and budget preflight tests in `tests/chinese/test_runtime.py`.
- [X] T008 Implement TOML loading, profile overlays, `LAB3_MODE`, `LAB3_CASIA_ROOT`, `LAB3_ARTIFACT_ROOT`, and validation in `src/lab3/chinese/config.py`.
- [X] T009 Implement provenance-tagged run manifests, stable fingerprints, and atomic artifact commit/load in `src/lab3/chinese/artifacts.py`.
- [X] T010 Implement device/library checks and RAM, VRAM, disk, and time-budget preflight in `src/lab3/chinese/runtime.py`.
- [X] T011 Add shared contract fixtures and deterministic synthetic CASIA/HMM helpers in `tests/chinese/fixtures.py`.

**Checkpoint**: Configs reject invalid runs before writing outputs; committed artifacts carry their input/config hashes and can be loaded only when compatible.

---

## Phase 3: User Story 1 — Prepare CASIA and stage manifests (Priority: P1) 🎯 MVP

**Goal**: Read GNT/DGRL records without converting the corpus to individual image files and produce reproducible manifests and synchronized frame plans.

**Independent Test**: Synthetic GNT/DGRL fixtures parse with correct offsets, tags, Unicode, and dimensions; frame plans produce matching frame indices for GMM and CNN crops; stage manifests enforce writer separation and never include ICDAR in fitting data.

### Tests for User Story 1

- [X] T012 [P] [US1] Write failing GNT record-offset, length, and label tests in `tests/chinese/test_gnt.py`.
- [X] T013 [P] [US1] Write failing DGRL header, GBK-tag, line bitmap, and raw-garbage tests in `tests/chinese/test_dgrl.py`.
- [X] T014 [P] [US1] Write failing frame synchronization, crop-shape, and empty-ink tests in `tests/chinese/test_frames.py`.
- [X] T015 [P] [US1] Write failing vocabulary, writer-map, split-isolation, and manifest-hash tests in `tests/chinese/test_manifests.py`.

### Implementation for User Story 1

- [X] T016 [P] [US1] Implement indexed GNT archive/member reading and validated record parsing in `src/lab3/chinese/data/gnt.py`.
- [X] T017 [P] [US1] Implement DGRL page/line parsing, GBK decoding, bitmap extraction, and raw-tag retention in `src/lab3/chinese/data/dgrl.py`.
- [X] T018 [US1] Implement source inventory, archive hashes, vocabulary, canonical/SEN writer maps, and stage manifests in `src/lab3/chinese/data/manifest.py`.
- [X] T019 [US1] Implement Otsu normalization, shared centerline/frame coordinates, and 48×48 CNN/SEN frame extraction in `src/lab3/chinese/data/frames.py`.
- [X] T020 [US1] Implement Hanning/Sobel directional 256D frame features and train-only streaming PCA to 50D in `src/lab3/chinese/data/features.py`.
- [X] T021 [US1] Implement bounded member/shard caching and feature/frame readers in `src/lab3/chinese/data/readers.py`.
- [X] T022 [US1] Create `notebook/chinese/01_prepare_casia.ipynb` with a single config cell, archive audit, manifest creation, centerline visualization, and smoke/preflight/pilot dispatch.

**Checkpoint**: Notebook 01 produces immutable stage manifests and verifies frame/feature alignment on synthetic data and a small real CASIA sample.

---

## Phase 4: User Story 2 — Train M0/M1 and decode lines (Priority: P1)

**Goal**: Train the statistical HMM/PHMM foundation, produce frame labels, and evaluate a shared decoder on a fixed development split.

**Independent Test**: Tiny known-path HMM fixtures yield finite forward/backward likelihoods and valid EM updates; exact chunked PHMM merge order matches exhaustive scoring on a small fixture; alignment labels have one valid state per frame; decoder and CER fixtures cover garbage, OOV, insertion, deletion, substitution, and empty output.

### Tests for User Story 2

- [X] T023 [P] [US2] Write failing graph topology, log-space forward/backward, and diagonal-GMM tests in `tests/chinese/test_hmm.py`.
- [X] T024 [P] [US2] Write failing EM occupancy, mixture-growth, and checkpoint-resume tests in `tests/chinese/test_em.py`.
- [X] T025 [P] [US2] Write failing full-covariance sufficient-statistic and exhaustive-versus-chunked merge tests in `tests/chinese/test_state_tying.py`.
- [X] T026 [P] [US2] Write failing forced-alignment path and free-decoding/CER tests in `tests/chinese/test_decoder.py`.

### Implementation for User Story 2

- [X] T027 [P] [US2] Implement transcript graphs, left-to-right states, and the four configured garbage roles in `src/lab3/chinese/hmm/graph.py`.
- [X] T028 [US2] Implement diagonal GMM emissions, log-space forward/backward, embedded Baum–Welch, occupancy checks, and mixture growth in `src/lab3/chinese/hmm/gmm.py` and `src/lab3/chinese/hmm/em.py`.
- [X] T029 [US2] Implement float64 posterior moments and sharded 50×50 full second moments in `src/lab3/chinese/hmm/statistics.py`.
- [X] T030 [US2] Implement data-driven question trees, exact chunked split/merge scoring, compact lazy-invalidated queue, and tied GMM re-estimation in `src/lab3/chinese/hmm/state_tying.py`.
- [X] T031 [US2] Implement transcript-constrained Viterbi alignment and state-prior estimation in `src/lab3/chinese/hmm/alignment.py`.
- [X] T032 [US2] Implement shared GMM/PHMM emission scoring, lexical path decoding, garbage handling, and reference CER in `src/lab3/chinese/hmm/decoder.py` and `src/lab3/chinese/evaluation/cer.py`.
- [X] T033 [US2] Implement resumable M0/M1/alignment stage runners and occupancy/resource reports in `src/lab3/chinese/training/hmm_runner.py`.
- [X] T034 [US2] Create `notebook/chinese/02_train_hmm_phmm.ipynb` with `m0`, `m1`, `align`, `dev_decode`, and `all` stages, artifact checks, and smoke/preflight/pilot dispatch.

**Checkpoint**: M0/M1 and decoder pass synthetic fixtures and a bounded real-data pilot. The pilot report includes coverage, alignment failure rate, garbage occupancy, CER, RAM, disk, and elapsed time.

---

## Phase 5: User Story 3 — Train M2 CNN–PHMM baseline (Priority: P1)

**Goal**: Train the 14-convolution PHMM-state classifier from M1 labels and decode development lines with the shared decoder.

**Independent Test**: Layer and tensor shapes match the plan; CE and backward are finite; scheduler counts logical 1,000-frame batches; checkpoints reload; decoder scores use the same state map and priors as M1.

### Tests for User Story 3

- [X] T035 [P] [US3] Write failing M2 layer-shape, pooling, output-class, and CE tests in `tests/chinese/test_cnn_phmm.py`.
- [X] T036 [P] [US3] Write failing logical-batch scheduler, valid-frame masking, and resumable-checkpoint tests in `tests/chinese/test_cnn_training.py`.

### Implementation for User Story 3

- [X] T037 [US3] Implement the 14-convolution CNN–PHMM architecture and state-map-sized output head in `src/lab3/chinese/models/cnn_phmm.py`.
- [X] T038 [US3] Implement frame CE, logical 1,000-frame batches, SGD schedule, and validated checkpoint resume in `src/lab3/chinese/training/cnn_runner.py`.
- [X] T039 [US3] Implement CNN score adaptation for the shared decoder and development prediction output in `src/lab3/chinese/hmm/decoder.py` and `src/lab3/chinese/evaluation/predictions.py`.
- [X] T040 [US3] Create `notebook/chinese/03_train_cnn_phmm.ipynb` with M1 artifact/hash checks and smoke/preflight/pilot/train dispatch.

**Checkpoint**: A bounded run trains and reloads M2, then reports finite dev CER on the same line IDs used by M1.

---

## Phase 6: User Story 4 — Pretrain M3 SEN (Priority: P1)

**Goal**: Train the writer classifier with the published custom GRU equations, valid-frame masking, and auditable scheduler units.

**Independent Test**: Custom GRU agrees with a fixed equation-level fixture; padding does not change encoded outputs or IDL; every writer class in dev remains represented in train; scheduler counters and resume agree at and across multiple 4M thresholds.

### Tests for User Story 4

- [X] T041 [P] [US4] Write failing convolution, custom-GRU equation, masked-mean, and writer-logit tests in `tests/chinese/test_sen.py`.
- [X] T042 [P] [US4] Write failing padding-invariance, writer-holdout, IDL, and valid-frame/images scheduler tests in `tests/chinese/test_sen_training.py`.

### Implementation for User Story 4

- [X] T043 [US4] Implement the five-convolution image encoder and paper-equation GRU with sequence lengths in `src/lab3/chinese/models/sen.py`.
- [X] T044 [US4] Implement masked IDL, writer metrics, length bucketing, and logical-batch loss in `src/lab3/chinese/training/sen_data.py` and `src/lab3/chinese/evaluation/writer_metrics.py`.
- [X] T045 [US4] Implement SEN SGD, configurable `valid_frames_seen`/`images_seen` decay counters, dev checkpoint selection, and strict resume in `src/lab3/chinese/training/sen_runner.py`.
- [X] T046 [US4] Create `notebook/chinese/04_train_sen.ipynb` with writer-manifest checks, LR trajectory report, and smoke/preflight/pilot/train dispatch.

**Checkpoint**: A bounded run completes forward/backward and checkpoint reload; its report includes dev IDL, top-1, both scheduler trajectories, and resource use.

---

## Phase 7: User Story 5 — Train FAST core E13/E14 (Priority: P1)

**Goal**: Run M6 Connection 2 with `tau=3`, initialize from locked M2/M3, and resume epoch 2 from the committed epoch-1 checkpoint.

**Independent Test**: Local-style tensors have expected size, boundary replication respects valid lengths, zero adapter output matches M2, the M2 backbone and BatchNorm remain frozen, gradients reach intended trainable modules, and E13→E14 resumes without changing immutable inputs.

### Tests for User Story 5

- [X] T047 [P] [US5] Write failing FAST local-context, boundary, fusion-shape, and adapter-initialization tests in `tests/chinese/test_fast.py`.
- [X] T048 [P] [US5] Write failing frozen-backbone/BatchNorm, gradient-routing, optimizer, and E13-to-E14 resume tests in `tests/chinese/test_fast_training.py`.

### Implementation for User Story 5

- [X] T049 [US5] Implement full-window/three-point local context, all three fusion strategies, and five channel adapters in `src/lab3/chinese/models/fast.py`.
- [X] T050 [US5] Implement M2/M3 checkpoint compatibility checks, frozen M2/BatchNorm behavior, valid-frame state CE, and atomic E13/E14 checkpointing in `src/lab3/chinese/training/fast_runner.py`.
- [X] T051 [US5] Create `notebook/chinese/05_train_fast.ipynb` with one config cell for fusion, tau, context, mode, target epochs, and resume.

**Checkpoint**: E13 and E14 can be produced as one immutable run; the report records both epoch checkpoints, config/source hashes, dev CER, and GPU memory.

---

## Phase 8: User Story 6 — Run the 12-config FAST ablation matrix (Priority: P2)

**Goal**: Reuse the common trainer for M4/M5/M6 × `tau` 0–3 with identical locked source checkpoints and comparable data order.

**Independent Test**: All 12 combinations pass forward/backward/shape checks; run IDs/config hashes are unique; initialization checkpoint hashes, split, and evaluation protocol match; E13/E14 continuation is represented once as epoch 1 and epoch 2 results.

### Tests for User Story 6

- [X] T052 [P] [US6] Write failing 12-config expansion, run-identity, and shared-checkpoint validation tests in `tests/chinese/test_fast_matrix.py`.

### Implementation for User Story 6

- [X] T053 [US6] Implement deterministic M4/M5/M6 × tau 0–3 job expansion and matrix summary in `src/lab3/chinese/training/fast_matrix.py`.
- [X] T054 [US6] Add ablation selection, resume, and run-history cells to `notebook/chinese/05_train_fast.ipynb` without duplicating model code.
- [X] T055 [US6] Implement matrix CER, delta-from-paper, and checkpoint/config provenance tables in `src/lab3/chinese/evaluation/reports.py`.

**Checkpoint**: The full matrix can be enumerated and smoke-tested without launching full training; each result row can be traced to source, config, split, and checkpoint hashes.

---

## Phase 9: User Story 7 — Evaluate and release the Python source bundle (Priority: P1)

**Goal**: Produce reproducible reports and publish the implemented notebook/source/config bundle as one private Kaggle Dataset for Kaggle account profile `nvtd` (owner slug `nvtd1796`).

**Independent Test**: Local evaluation separates CASIA dev, full ICDAR, and writer support/query protocols; an allowlisted ZIP excludes data/checkpoints/credentials, passes extracted-bundle hash/import/notebook smoke checks, and Kaggle reports a completed private dataset version.

### Tests for User Story 7

- [X] T056 [P] [US7] Write failing CER aggregation, prediction protocol, and fixed-line-set report tests in `tests/chinese/test_evaluation.py`.
- [X] T057 [P] [US7] Write failing ZIP allowlist, clean-notebook, file-hash, and extracted-bundle import tests in `tests/chinese/test_kaggle_bundle.py`.

### Implementation for User Story 7

- [X] T058 [US7] Implement protocol-aware prediction validation, CER aggregation, and evaluation reports in `src/lab3/chinese/evaluation/evaluate.py`.
- [X] T059 [US7] Create `notebook/chinese/06_evaluate_chinese.ipynb` for locked-checkpoint evaluation, prediction export, CER tables, and optional style visualization.
- [X] T060 [US7] Implement deterministic allowlist ZIP construction and `bundle-manifest.json` generation in `scripts/package_chinese_dataset.py`.
- [X] T061 [US7] Implement `scripts/package_chinese_dataset.py` to write license-validated metadata at `dist/kaggle/fast-chinese-source/dataset-metadata.json` and package `docs/chinese/KAGGLE_FAST_CHINESE_SOURCE.md` as archive-root `README.md` with exact Kaggle `source_root` instructions.
- [X] T062 [US7] Verify profile `nvtd` maps to owner slug `nvtd1796`, upload or version the private `nvtd1796/fast-chinese-source` dataset, and record the Kaggle version and bundle SHA-256 in `dist/kaggle/fast-chinese-source-release.json`.
- [X] T063 [US7] Run the released bundle smoke from its mounted/extracted layout and record the result in `dist/kaggle/fast-chinese-source-release.json`.

**Checkpoint**: The published dataset contains only implemented notebooks, Python source, configs, dependency declarations, README, and bundle manifest; CASIA archives and training artifacts remain separate inputs.

---

## Phase 10: User Story 8 — Compare optional M7 writer-code adaptation (Priority: P3)

**Goal**: Implement WCNN–PHMM and the separate fixed support/query protocol when resources allow.

**Independent Test**: Writer-code updates use support labels only; query IDs are identical across M2/FAST/M7; support/query never overlap; output reports a separate protocol and excludes these CER values from the full-ICDAR table.

### Tests for User Story 8

- [ ] T064 [P] [US8] Write failing writer-code projection, support/query isolation, and shared-query tests in `tests/chinese/test_writer_code.py`.

### Implementation for User Story 8

- [ ] T065 [US8] Implement five projection matrices, per-writer codes, pseudo-state adaptation, and checkpointing in `src/lab3/chinese/models/writer_code.py` and `src/lab3/chinese/training/writer_code_runner.py`.
- [ ] T066 [US8] Create `notebook/chinese/07_train_writer_code.ipynb` with support-size controls and fixed-query reporting.
- [ ] T067 [US8] Implement nested support pools, query manifests, and the separate M7 comparison report in `src/lab3/chinese/evaluation/support_query.py`.

**Checkpoint**: M7 is reported only as a separate optional experiment; if incomplete, omit notebook 07 from the Kaggle bundle and state that in its README.

---

## Phase 11: Polish and cross-cutting verification

**Purpose**: Validate the integrated core workflows and preserve release/run provenance.

- [X] T068 [P] Add Chinese pipeline usage, stage dependencies, and pilot gates to `notebook/chinese/README.md`.
- [X] T069 Run the quickstart unit-test, compile, and notebook-smoke commands and resolve failures in the affected `tests/chinese/`, `src/lab3/chinese/`, and `notebook/chinese/` files.
- [ ] T070 Run the bounded CASIA pilot from `notebook/chinese/01_prepare_casia.ipynb` through `notebook/chinese/06_evaluate_chinese.ipynb` and save its report under `artifacts/chinese/pilot/`.
- [ ] T071 Confirm the pilot acceptance criteria from `specs/002-fast-chinese-notebooks/quickstart.md` and keep full training locked until the pilot report is reviewed.

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)** precedes foundational work.
- **Foundational (Phase 2)** blocks every user story.
- **US1** follows Phase 2 and creates data/manifests required by US2, US3, and US4.
- **US2** follows US1; it supplies M1 labels and the decoder for US3 and US5.
- **US3** follows US2. **US4** follows US1 and can run independently of US2/US3 at the code/data level; resource limits may require separate GPU sessions.
- **US5** follows US3 and US4. **US6** follows US5 and uses the same locked checkpoints for all variants.
- **US7** packages and publishes completed P1/P2 deliverables after local bundle smoke. **US8** is optional and follows US2, US3, and US5.
- **Polish** follows all core deliverables; a full training run remains gated by pilot review.

### User Story Dependencies

| Story | Priority | Depends on | Independent acceptance |
|---|---|---|---|
| US1 CASIA preparation | P1 | Foundational | Synthetic parser/frame/manifest checks plus a small real-data audit |
| US2 M0/M1 and decoder | P1 | US1 | Known-path HMM, exact small tying fixture, alignment and decoder checks |
| US3 M2 CNN–PHMM | P1 | US2 | Shape/CE/scheduler/checkpoint checks and bounded dev decode |
| US4 M3 SEN | P1 | US1 | GRU equation, masking, writer split, scheduler, resume checks |
| US5 FAST E13/E14 | P1 | US3, US4 | Fusion/freeze/gradient checks and resumable two-epoch run |
| US6 12-run matrix | P2 | US5 | Complete valid matrix and matched provenance without full training |
| US7 evaluation/Kaggle release | P1 | US2–US6 core outputs | Protocol-separated CER and clean private source dataset bundle |
| US8 writer-code | P3 | US2, US3, US5 | Isolated support/query evaluation |

### Parallel Opportunities

- T005–T007 and T012–T015, T023–T026, T035–T036, T041–T042, T047–T048, T056–T057, and T064 are independent test files.
- Within US1, GNT and DGRL parsers can be implemented in parallel after fixture contracts exist; frame and manifest tests remain separate files.
- US4 model/trainer work can proceed in parallel with US2/US3 after US1 manifests exist, subject to available memory/GPU.
- Evaluation metrics and bundle tooling can proceed in separate files after the foundational artifact contract; Kaggle publishing waits for the completed bundle smoke.
- M7 remains optional and must not delay P1/P2 completion.

## Implementation Strategy

### MVP First

1. Complete setup and foundational contracts.
2. Deliver US1 data preparation and US2 M0/M1/decoder on a bounded CASIA subset.
3. Validate the pilot gates before extending to neural stages.
4. Deliver US3 M2 and US4 SEN, then US5 M6 `tau=3` E13/E14.
5. Package and privately publish the completed core notebooks/source/configs through US7.

### Incremental Delivery

1. Use synthetic fixtures and smoke mode to validate each module before real-data work.
2. Use the same fixed dev manifests for M0/M1/M2/FAST comparisons.
3. Complete the single M6 `tau=3` pilot before launching the remaining 11 ablation configurations.
4. Publish only after the extracted package passes local smoke and its dataset metadata has a valid code license. Keep full training and ICDAR final evaluation locked until pilot acceptance is reviewed.
5. Add optional M7 after the core source bundle is stable.

## Notes

- Every task uses `- [ ] T### [P?] [US#] Description with exact file path`; setup/foundational/polish tasks omit story labels.
- `[P]` appears only when tasks touch separate files and have no unfinished dependency.
- Every test task precedes its implementation task in the same story and must be observed failing for the expected reason.
- Do not put CASIA, checkpoints, credentials, Kaggle tokens, notebook outputs, or local environments in the source bundle.
- Do not run full training or final ICDAR evaluation as part of implementation; the pilot and explicit full-run gate are separate.
