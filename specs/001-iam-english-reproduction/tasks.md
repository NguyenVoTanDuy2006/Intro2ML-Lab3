---

description: "Actionable implementation tasks for the IAM English FAST reproduction"
---

# Tasks: Tái lập FAST tiếng Anh trên IAM

**Input**: Design documents from `specs/001-iam-english-reproduction/`

**Prerequisites**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md), [data-model.md](data-model.md), [contracts/notebook-run-config.md](contracts/notebook-run-config.md), [quickstart.md](quickstart.md)

**Tests**: No separate automated test suite is requested. The required notebook smoke, full-batch preflight, strict checkpoint reload and final evaluation are implementation acceptance tasks from the spec.

**Organization**: Tasks are grouped by the two independently verifiable user stories. Notebook deliverables stay self-contained for Kaggle; the author repository remains read-only.

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Establish the two notebook deliverables and record source provenance.

- [x] T001 [P] Document the author repository revision `5e868b55eafb7acdfef915b995ffb827fc5b03bd`, source file mapping, notebook reuse, and out-of-scope FWA note in `notebook/README.md`; keep `external/Fast-Writer-Adaptation/` unchanged.
- [x] T002 [P] Create `notebook/train-ocr.ipynb` by adapting the standalone IAM discovery, preprocessing and runtime/checkpoint patterns in `notebook/train-senocr.ipynb`; expose one `VARIANT` setting and remove the FWA stage path.
- [x] T003 [P] Create the SEN-only notebook at `notebook/train-sen.ipynb` by adapting the Kaggle config, audit and checkpoint/resume patterns from `notebook/train-senocr.ipynb`; remove OCR/FWA execution paths and store scalar history for later plotting without saving a plot image.

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Make both notebooks audit the same IAM inputs and preserve configuration identity before model-specific work begins.

- [x] T004 [P] Implement lazy IAM discovery, split parsing, grayscale preprocessing and audit output in `notebook/train-ocr.ipynb`; use partition enum `ocr_train`, `validation1`, `validation2`, `test`, `sen_train`, `sen_holdout`, convert transcript `|` to space, require image paths to resolve and line IDs to be unique within a partition, keep only source status `ok`, reject OCR writer leakage and any transcript character outside the exact source alphabet, and preserve raw counts.
- [x] T005 [P] Implement lazy IAM discovery, SEN split parsing, grayscale preprocessing and writer eligibility audit in `notebook/train-sen.ipynb`; retain only status `ok` among the 500 raw train holdout rows, require every holdout writer to have a usable train sample, preserve the class count 283, and record excluded holdout IDs.
- [x] T006 Implement run-manifest and atomic `best.pt`/`last.pt` save-resume helpers in `notebook/train-ocr.ipynb` and `notebook/train-sen.ipynb`; keep `run_id` stable across resume and unique for a new config, record task/variant and runtime, write `history.json` after every completed validation epoch with train/validation loss, task metrics, epoch duration and peak GPU memory, require an exact match for architecture, split fingerprint, seed, image size, batch, LR, vocabulary/writer mapping, preprocessing and source hash before resume, and store optimizer/progress state in `last.pt`.

**Checkpoint**: Both notebook skeletons resolve IAM and print auditable split/config metadata; resume cannot silently accept a changed run contract.

---

## Phase 3: User Story 1 — So sánh ba recognizer OCR (Priority: P1) 🎯 MVP

**Goal**: Train M1, M2 and M3 under one IAM OCR protocol, select using validation1, and report final CER/WER on test only after checkpoint selection.

**Independent Test**: For M1/M2/M3, model manifests show the intended switches and classifier dimensions, smoke and full-batch preflight pass with logits `[222,B,81]`, losses/gradients are finite, strict checkpoint reload succeeds, and validation1 selection uses CER then WER then earlier epoch. The final test is not used for selection.

### Implementation for User Story 1

- [x] T007 [US1] Adapt the author IAM OCR CNN/residual trunk, normalization, pooling and two-BiLSTM path in `notebook/train-ocr.ipynb`; record source topology and code-derived dimensions in the model manifest.
- [x] T008 [US1] Add `use_ham` and `use_visual_context` switches to the OCR model in `notebook/train-ocr.ipynb`; map M1 to `(False,False)`, M2 to `(True,False)`, M3 to `(True,True)`, disable both SEB and SimAM/PFM when HAM is off, and use classifier input 512 for M1/M2 versus 1024 for M3.
- [x] T009 [US1] Implement OCR train-only augmentation and image tensor creation in `notebook/train-ocr.ipynb`; rotate from `[-0.5,-0.3,-0.1,0.1,0.3,0.5]` degrees and shear from `[-0.5,-0.3,-0.1,0.3,0.5]` radians with marginal probability 0.25 each (0.125 jointly), rotate before shear, constant fill 0 and interpolation order 1, augment before resize/padding, produce `[1,124,1751]`, and leave SEN/validation/test unaugmented with no `RandomAffine`.
- [x] T010 [US1] Implement character encoding, CTC feasibility checks, greedy decode and corpus CER/WER in `notebook/train-ocr.ipynb`; use the exact IAM alphabet/order, `_` as blank index 0, class count 81, target length equal to transcript length, input length equal to emitted timesteps, reject unknown characters, collapse repeated symbols before removing blank, and use `CTCLoss(reduction="sum")` without dividing by batch.
- [x] T011 [US1] Implement OCR optimization, validation and checkpoint selection in `notebook/train-ocr.ipynb`; use image size 124×1751, global batch 20, RMSProp LR 0.0005, fixed LR, seed 42 and 400 total epochs, no AMP/scheduler/gradient clipping, save `last.pt` after every completed epoch and each safe time-budget stop, update `best.pt` when validation1 CER improves, and persist per-epoch train/validation loss plus CER/WER in `history.json`; select minimum validation1 CER with WER and earlier-epoch tie-breaks.
- [ ] T012 [US1] Run smoke and one full-batch preflight for M1, M2 and M3 in `notebook/train-ocr.ipynb`; verify layer/channel/kernel/pooling/attention/fusion manifests, output `[222,B,81]`, CTC alignment, finite loss/gradients, peak GPU memory and strict save/reload before any 400-epoch run.
- [ ] T013 [US1] Run M1, M2 and M3 to 400 total epochs through `notebook/train-ocr.ipynb`, resuming only with matching `last.pt` contracts; lock each best validation1 checkpoint before test evaluation and record `history.json`, test CER/WER, runtime, split counts and checkpoint provenance in the Kaggle run outputs.

**Checkpoint**: OCR-only workflow is independently runnable; all three variants have a selected validation checkpoint and final test metrics with matching run manifests.

---

## Phase 4: User Story 2 — Huấn luyện SEN độc lập (Priority: P1)

**Goal**: Train an independent IAM writer classifier with the specified four-convolution SEN topology and a train-only writer holdout.

**Independent Test**: The SEN manifest confirms four conv blocks, channels `1→16→32→64→128`, no BatchNorm, one BiLSTM and 283 classes; full global batch 64 splits to 32 per T4, logits are `[B,283]`, checkpoint reload passes, and best model is selected by holdout top-1 accuracy.

### Implementation for User Story 2

- [x] T014 [US2] Implement the SEN model in `notebook/train-sen.ipynb` with four 3×3 convolution blocks, channels `1→16→32→64→128`, pooling `3×3/2`, `2×2/2`, `2×2/2`, `(2,1)/(2,1)`, map `128→32`, one BiLSTM hidden size 128 bidirectional, temporal mean pooling and classifier `256→283`; set BatchNorm off in every block.
- [x] T015 [US2] Implement SEN IDL training and validation in `notebook/train-sen.ipynb`; use global batch 64, RMSProp LR 0.0005, 400 total epochs, seed 42, no augmentation, no AMP/scheduler/gradient clipping, `DataParallel` on GPU IDs `[0,1]`, save `last.pt` after every completed epoch and each safe time-budget stop, update `best.pt` when holdout top-1 accuracy improves, persist per-epoch train/validation loss and holdout accuracy in `history.json`, and select the highest top-1 accuracy on the filtered IAM-train holdout only.
- [ ] T016 [US2] Run SEN smoke and a full-batch preflight in `notebook/train-sen.ipynb`; require two detected T4s, verify 32 samples per GPU on a full batch, logits `[B,283]`, no BatchNorm modules, finite loss/gradients, per-GPU peak VRAM and strict checkpoint reload.
- [ ] T017 [US2] Run SEN to 400 total epochs through `notebook/train-sen.ipynb`, resuming only with a matching run contract; record `history.json`, raw/usable train and holdout counts, excluded writer/sample IDs, best holdout accuracy, runtime, GPU topology and checkpoint provenance in Kaggle outputs.

**Checkpoint**: SEN-only workflow produces an independently selected writer checkpoint without using validation1 or test writer IDs.

---

## Phase 5: Polish & Cross-Cutting Concerns

**Purpose**: Make the two deliverables easy to run and ensure their claims match the actual scope and evidence.

- [x] T018 [P] Update `notebook/README.md` with the finished notebook names, Kaggle input/accelerator steps, smoke versus full-batch preflight, resume/output handling, source attribution, paper-versus-code-derived settings, and explicit M4/joint-training limitation.
- [x] T019 [P] Reconcile `specs/001-iam-english-reproduction/quickstart.md` with the implemented cells and output paths; confirm it does not claim that smoke/preflight outputs are research metrics or that the feature reproduces full Table 6.

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies; T001–T003 can proceed in parallel because they target separate output files and read the existing notebook/repo as sources.
- **Foundational (Phase 2)**: Depends on the notebook skeletons. T004 and T005 can proceed in parallel because they edit separate notebooks; T006 follows both.
- **User Stories (Phase 3+)**: Both depend on Phase 2. US1 and US2 can be implemented in parallel because each owns a separate notebook. Run long Kaggle jobs sequentially if they share the same account quota or accelerator allocation.
- **Polish (Phase 5)**: Depends on both user stories and their final run metadata.

### User Story Dependencies

- **User Story 1 (P1)**: Starts after Phase 2; independent of SEN. It is the suggested MVP because it delivers the three requested OCR ablations and Table 6 comparison rows.
- **User Story 2 (P1)**: Starts after Phase 2; independent of OCR. It can be developed alongside US1, but SEN does not join M3 in this feature.

### Parallel Opportunities

- Setup: T001, T002 and T003 may run concurrently.
- Foundation: T004 and T005 may run concurrently; T006 waits for both.
- Story work: after foundation, US1 tasks can be handled in `notebook/train-ocr.ipynb` while US2 tasks are handled in `notebook/train-sen.ipynb`. Within each story, model/data/trainer edits share one notebook and should be sequenced to avoid cell conflicts.
- Final Kaggle training jobs are compute-bound and may share quota; parallel coding does not imply parallel long training sessions.

### Parallel Example: Setup and Story Work

```text
Setup:
  T001 -> notebook/README.md
  T002 -> notebook/train-ocr.ipynb
  T003 -> notebook/train-sen.ipynb

After T004–T006:
  US1: T007–T012 -> notebook/train-ocr.ipynb
  US2: T014–T016 -> notebook/train-sen.ipynb
```

---

## Implementation Strategy

### MVP First (User Story 1)

1. Complete Setup and Foundation.
2. Implement M1/M2/M3 in `notebook/train-ocr.ipynb`.
3. Pass smoke and full-batch preflight for every variant.
4. Run the 400-epoch OCR experiments, resume across sessions if needed, and evaluate test only after checkpoint selection.
5. Add the standalone SEN notebook workflow as User Story 2; keep its model checkpoint independent.

### Incremental Delivery

1. Complete Setup + Foundation → both notebooks can audit IAM and preserve run contracts.
2. Complete US1 → OCR-only checkpoints and metrics can be reviewed without SEN.
3. Complete US2 → standalone SEN checkpoint and holdout accuracy can be reviewed.
4. Complete Polish → notebook docs and quickstart reflect the evidence and scope.

## Implementation status

Notebook source and documentation tasks are implemented. T012, T016 and the 400-epoch run tasks T013/T017 remain unchecked because they require Kaggle IAM inputs and GPU sessions; no smoke, preflight, or research training run has been claimed here.

## Notes

- Every task uses the required checklist form `- [ ] Tnnn [P?] [USn?] ...` and contains an exact repository path.
- `[P]` is reserved for tasks that edit separate files and do not depend on unfinished work.
- Automated unit/contract test tasks are omitted because the spec does not request a test suite; smoke/full-batch checks remain required acceptance work.
- Test-split data is for final OCR reporting only; it is not used for model or hyperparameter selection.
