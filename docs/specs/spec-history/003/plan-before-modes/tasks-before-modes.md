---

description: "Tasks for the five-variant IAM OCR benchmark notebook"
---

# Tasks: Benchmark FAST IAM OCR Models

**Input**: Design documents from `specs/003-iam-ocr-benchmark/`

**Prerequisites**: `plan.md`, `spec.md`, `research.md`, `data-model.md`, `contracts/benchmark-run-config.md`, `quickstart.md`

**Tests**: No separate test suite is requested. Implement the synthetic preflight and notebook validation gates required by the spec.

**Organization**: Tasks are grouped by user story so checkpoint validation, accuracy evaluation, and reporting can be reviewed as distinct increments.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel without editing the same file or depending on unfinished tasks.
- **[Story]**: User story label for story-phase tasks.
- All implementation tasks identify the target notebook or documentation path.

## Phase 1: Setup

**Purpose**: Create the standalone benchmark notebook entry point.

- [X] T001 Create `notebook/benchmark-iam-ocr.ipynb` with section headings for configuration, runtime, model loading, preflight, IAM evaluation, metrics, timing, and saved outputs.

---

## Phase 2: Foundational

**Purpose**: Establish shared runtime and inference conventions required by all user stories.

- [X] T002 Add a single configuration cell in `notebook/benchmark-iam-ocr.ipynb` for IAM root, the five explicit checkpoint/manifest/hash inputs, output root, batch size 16, GPU IDs `[0, 1]`, image size `(124, 1751)`, alphabet/blank contract, warm-up count, and timing-pass count.
- [X] T003 Add runtime discovery in `notebook/benchmark-iam-ocr.ipynb` that records Python, PyTorch, CUDA, GPU names and memory, verifies both Tesla T4 devices, and fails before test access if either GPU is unavailable.
- [X] T004 Add shared output-directory, run-ID, deterministic seed, structured logging, and run-status helpers in `notebook/benchmark-iam-ocr.ipynb`; represent run states as configured, inputs_validated, all_models_preflighted, evaluating, complete, or incomplete.
- [X] T005 Add shared CTC tensor-shape and alphabet-contract helpers in `notebook/benchmark-iam-ocr.ipynb`, including the 81-class mapping and blank `_` at index 0.
- [X] T006 Update `specs/003-iam-ocr-benchmark/data-model.md`, `specs/003-iam-ocr-benchmark/contracts/benchmark-run-config.md`, and `specs/003-iam-ocr-benchmark/quickstart.md` to encode clarified transcript normalization, fail-incomplete handling for invalid `ok` rows, and CER/WER storage/display as percentages on a 0–100 scale.

**Checkpoint**: The notebook has explicit run inputs and can establish the required T4×2 runtime before any IAM test data is opened.

---

## Phase 3: User Story 1 — Validate the five selected checkpoints (Priority: P1)

**Goal**: Ensure each locked checkpoint loads into the architecture and inference path used to train that exact variant, and ensure all five pass preflight before test data access.

**Independent Test**: With five valid checkpoint bundles, all variants strict-load and produce finite synthetic logits; with a missing, mismatched, or incomplete bundle, the notebook identifies the model and stops before reading IAM test images or transcripts.

### Implementation for User Story 1

- [X] T007 [US1] Port the OCR architecture definition from `notebook/train-ocr.ipynb` into the model-definition section of `notebook/benchmark-iam-ocr.ipynb`, preserving M1 flags `(use_ham=False, use_visual_context=False)`, M2 `(True, False)`, and M3 `(True, True)`.
- [X] T008 [US1] Port the joint FWA recognizer, SEN, and Bridge definitions from `notebook/train-fwa.ipynb` into `notebook/benchmark-iam-ocr.ipynb`, preserving M4-global `style_variant="global"` and M4-local `style_variant="connection2_tau3", tau=3`.
- [X] T009 [US1] Implement explicit variant-to-checkpoint dispatch in `notebook/benchmark-iam-ocr.ipynb`; require a separate path, run manifest, selected epoch, SHA-256, completion state, and training contract for each of M1, M2, M3, M4-global, and M4-local.
- [X] T010 [US1] Implement checkpoint contract validation and strict loading in `notebook/benchmark-iam-ocr.ipynb`, checking model identity/flags, M4 Bridge identity and tau, alphabet order, blank index, input size, dataset fingerprint, selected epoch, file hash, and state-dict keys/shapes.
- [X] T011 [US1] Add a batch-first wrapper in `notebook/benchmark-iam-ocr.ipynb` so each replica returns `[B,T,C]` for `DataParallel` gather on dimension 0, then convert gathered output back to CTC `[T,B,C]`.
- [X] T012 [US1] Implement per-variant synthetic preflight in `notebook/benchmark-iam-ocr.ipynb` using global batch `[16,1,124,1751]`; record observed GPU shards and require `{0: 8, 1: 8}`, finite logits with 81 classes and valid CTC time dimensions.
- [X] T013 [US1] Extend the synthetic preflight in `notebook/benchmark-iam-ocr.ipynb` to inspect M4 SEN sequence and Bridge outputs, verify global broadcast adapters for M4-global, and verify Connection 2 with `tau=3` and width-aligned adapters for M4-local.
- [X] T014 [US1] Enforce the test-data access boundary in `notebook/benchmark-iam-ocr.ipynb`: construct or iterate the IAM test dataset only after all five strict-load and synthetic preflight checks pass; write a model-specific failure report and stop otherwise.

**Checkpoint**: All five model variants have independent strict-load and synthetic-forward evidence on both T4 GPUs, with no test records read before the gate passes.

---

## Phase 4: User Story 2 — Compare accuracy on the shared IAM test split (Priority: P1)

**Goal**: Run all five trained models over the same usable IAM test lines with a common preprocessing, decoding, and corpus-metric protocol.

**Independent Test**: Each model's predictions reference the same complete set of valid `ok` test line IDs and transcripts; an invalid `ok` row makes the run incomplete, and percentage CER/WER can be recomputed from saved numerators and denominators.

### Implementation for User Story 2

- [X] T015 [US2] Implement IAM line-split parsing in `notebook/benchmark-iam-ocr.ipynb` after the checkpoint gate, filter status `ok`, and report raw/usable counts plus dataset fingerprint; if an `ok` row has a missing/unreadable image, missing transcript, or out-of-alphabet character, mark the run incomplete, record its line ID and error, and do not skip or repair it; compare the usable count with the current audit value of 1,480.
- [X] T016 [US2] Implement shared line-image preprocessing in `notebook/benchmark-iam-ocr.ipynb` to match the selected training contracts at grayscale size 124×1751 and pixel convention, with augmentation disabled.
- [X] T017 [US2] Implement one shared greedy CTC decoder and transcript normalization/tokenization path in `notebook/benchmark-iam-ocr.ipynb`: map IAM `|` separators to spaces, preserve case/punctuation/characters, do not lowercase or normalize punctuation, split WER tokens on whitespace, and use no language model or lexicon.
- [X] T018 [US2] Implement corpus-level CER/WER in `notebook/benchmark-iam-ocr.ipynb` as percentages `100 × total edit errors / reference character or word count`; retain error numerators, denominators, and evaluated line count so displayed percentages can be recomputed.
- [X] T019 [US2] Implement sequential full-split evaluation in `notebook/benchmark-iam-ocr.ipynb` so all five variants consume the same ordered test records and each result is marked complete only after every usable line is processed.
- [X] T020 [US2] Add evaluation failure handling in `notebook/benchmark-iam-ocr.ipynb` so a model-specific inference or data error marks the run incomplete and prevents partial metrics from appearing as a completed five-model comparison.

**Checkpoint**: Each of the five models has a complete prediction set over the same test IDs and auditable corpus CER/WER values, or the run is explicitly incomplete.

---

## Phase 5: User Story 3 — Compare speed and preserve benchmark evidence (Priority: P2)

**Goal**: Produce comparable T4×2 inference timing and save results, predictions, and provenance for later plots and error analysis.

**Independent Test**: A completed run has five summary rows with CER/WER on a 0–100 percentage scale, per-line predictions for every model/test line pair, a run manifest with checkpoint/runtime provenance, and timing measurements captured under the same synchronized protocol.

### Implementation for User Story 3

- [X] T021 [US3] Implement shared inference timing in `notebook/benchmark-iam-ocr.ipynb` using both T4 GPUs, batch 16, 10 warm-up batches, and 3 full measured passes per model; synchronize both devices around each pass and include `DataParallel` scatter/gather while excluding image loading, preprocessing, decoding, and edit-distance work.
- [X] T022 [US3] Compute median full-pass seconds, milliseconds per line, and lines per second in `notebook/benchmark-iam-ocr.ipynb`; record observed 8/8 device shards and label speed as comparative to the T4×2 protocol.
- [X] T023 [US3] Save per-line references, hypotheses, line IDs, and per-line character/word edit counts plus reference denominators for all five variants to `predictions.csv` under `/kaggle/working/benchmark/<benchmark_id>/`.
- [X] T024 [US3] Save `summary.csv` with exactly one row per completed variant, including checkpoint epoch/hash, sample count, CER/WER percentages on a 0–100 scale, raw error numerators/denominators, timing, throughput, and status, under `/kaggle/working/benchmark/<benchmark_id>/` only when all five variants complete.
- [X] T025 [US3] Save `run_manifest.json` in `/kaggle/working/benchmark/<benchmark_id>/` with IAM audit/fingerprint, model dispatch, checkpoint paths/hashes/epochs/contracts, decoder and metric protocol, timing settings, runtime/devices, output paths, and final status.
- [X] T026 [US3] Add incomplete-run output handling in `notebook/benchmark-iam-ocr.ipynb` that writes `failure_report.json` with model, stage, completed sample count, and diagnostic details without presenting partial results as a complete comparison.
- [X] T027 [US3] Add an explicit result note in `notebook/benchmark-iam-ocr.ipynb` identifying M4-local as the IAM Connection 2/τ=3 group variant and avoiding a claim that it is a directly reported FAST IAM result.

**Checkpoint**: A complete benchmark can be independently audited from its summary, per-line predictions, and run manifest; failures remain clearly incomplete.

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: Validate the notebook artifact and keep its run instructions aligned with the implementation.

- [X] T028 Validate notebook JSON and code-cell syntax in `notebook/benchmark-iam-ocr.ipynb` without running training or changing any checkpoint.
- [ ] T029 Run the synthetic all-model preflight for `notebook/benchmark-iam-ocr.ipynb` on Kaggle and confirm both T4 shards receive 8 samples, all five outputs are finite and CTC-compatible, and test access remains blocked if any model fails.
- [ ] T030 Complete one Kaggle benchmark run using the finished checkpoints and verify all five models use the same test line-ID set and the saved outputs satisfy `specs/003-iam-ocr-benchmark/contracts/benchmark-run-config.md`.
- [X] T031 Update `specs/003-iam-ocr-benchmark/quickstart.md` with the final notebook input layout, exact configuration field names, preflight launch steps, and locations of complete/incomplete run artifacts.

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies.
- **Foundational (Phase 2)**: Depends on T001; blocks all user stories.
- **User Story 1 (Phase 3)**: Depends on Phase 2; provides the strict-load and preflight gate required before test access.
- **User Story 2 (Phase 4)**: Depends on User Story 1 passing; consumes only the post-preflight test split.
- **User Story 3 (Phase 5)**: Depends on the shared model execution path from User Story 1 and completed inference from User Story 2.
- **Polish (Phase 6)**: Depends on the notebook implementation; full Kaggle evaluation follows successful static validation and synthetic preflight.

### User Story Dependencies

- **US1 (P1)**: Can begin after the foundational configuration/runtime helpers; no test dataset access is required.
- **US2 (P1)**: Requires US1's five-model gate to pass; accuracy evaluation is not independently meaningful without valid matching checkpoints.
- **US3 (P2)**: Requires the common inference path from US1 and full-split model execution from US2; timing and saved results must use the same samples and run identity.

### Parallel Opportunities

- The notebook is one artifact, so its implementation tasks should be done sequentially to avoid conflicting edits to the same file.

**US1 example**: After the model definitions in T007–T008 exist, reviewers can independently inspect M1, M2, M3, M4-global, and M4-local checkpoint manifests and report contract mismatches. Combine the read-only findings before finalizing T009; do not edit the shared notebook concurrently.

**US2 example**: After T020 produces a complete evaluation, one reviewer can verify test-line coverage in `predictions.csv` while another independently recomputes CER/WER from its saved error counts and reference denominators. Both are read-only checks on separate result properties.

**US3 example**: After T024–T025 write the result artifacts, one reviewer can verify timing calculations in `summary.csv` while another checks checkpoint provenance and run status in `run_manifest.json`; these checks do not modify model weights or test selection.

## Implementation Strategy

### MVP First

1. Complete Setup and Foundational phases.
2. Complete US1 and confirm strict loads plus synthetic T4×2 preflight for all five variants before test access.
3. Complete US2 to obtain comparable corpus CER/WER and per-line hypotheses.
4. Add US3 timing and provenance artifacts, then run the complete Kaggle workflow.

### Incremental Delivery

1. Deliver the checkpoint gate first; it can reject bad inputs without touching test data.
2. Add the common IAM evaluation path and verify all five variants use identical test IDs and decoding.
3. Add timing and result persistence after the accuracy path is stable.
4. Finish with a full Kaggle run and verify that either all five models are complete or the run is clearly marked incomplete.

## Notes

- `[P]` is omitted from notebook-editing tasks because they all target one notebook and have ordered dependencies.
- Checkpoint paths and manifest field names must be explicit; do not infer identity from filenames or use a latest-checkpoint glob.
- Keep `external/Fast-Writer-Adaptation/` unchanged; use `notebook/train-ocr.ipynb` and `notebook/train-fwa.ipynb` as architecture references.
- Select checkpoints only from validation records. The IAM test split is evaluation-only.
