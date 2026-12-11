---
description: "Dependency-ordered implementation tasks for IAM FWA style variants"
---

# Tasks: IAM FWA Style Variants

**Input**: Design documents from `specs/002-iam-fwa-style-variants/`

**Prerequisites**: `plan.md`, `spec.md`, `research.md`, `data-model.md`, `contracts/fwa-run-config.md`, and `quickstart.md`.

**Tests**: No separate automated test suite is requested. The spec requires smoke/preflight validation for each style before full training; those are included as run-validation tasks.

**Organization**: Tasks are grouped by user story. Shared notebook configuration and contract setup precede both style paths.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel because it touches a different file and has no unfinished-task dependency.
- **[Story]**: User-story ownership; omitted for shared setup, foundation, and polish tasks.
- Every task names the exact file path it changes or validates.

## Path Conventions

- Notebook: `notebook/train-fwa.ipynb`
- Existing FWA guidance: `notebook/README.md`, `specs/001-iam-english-reproduction/`
- Feature design: `specs/002-iam-fwa-style-variants/`

---

## Phase 1: Setup (Shared Documentation)

**Purpose**: Align current FWA guidance with the approved feature contract before implementation.

- [X] T001 [P] Update the FWA section in `specs/001-iam-english-reproduction/contracts/notebook-run-config.md` to use `STYLE_VARIANT=global|connection2_tau3`, training batch 16, validation batch 4, separate run identities, and the author-code versus paper-extension provenance stated in `specs/002-iam-fwa-style-variants/contracts/fwa-run-config.md`.
- [X] T002 [P] Update the FWA instructions in `notebook/README.md` and `specs/001-iam-english-reproduction/quickstart.md` to describe running the notebook once per style, attaching the same M3/SEN checkpoints, keeping settings identical, resuming each output separately, and withholding test until its checkpoint is locked.

---

## Phase 2: Foundational (Shared Notebook Configuration)

**Purpose**: Establish one immutable, variant-aware run contract used by both style paths.

- [X] T003 Add and validate `STYLE_VARIANT` values `global` and `connection2_tau3` in config cell 3 of `notebook/train-fwa.ipynb`; reject other values, require `TAU=3` for `connection2_tau3`, and derive a distinct `RUN_NAME` for each value.
- [X] T004 Separate loader batch settings in `notebook/train-fwa.ipynb`: training MUST use batch 16 and validation MUST use batch 4; apply batch 4 to final evaluation and keep batch 16 for full-batch preflight.
- [X] T005 Update `run_contract()` and resume/run-manifest handling in code cell 15 of `notebook/train-fwa.ipynb` to record the selected style, conditional tau, architecture dimensions, batch sizes, dataset fingerprint, M3/SEN checkpoint hashes, and reject a checkpoint from the other style.

**Checkpoint**: Both style runs can be configured and isolated before either Bridge path is added.

---

## Phase 3: User Story 1 - Train with global style (Priority: P1) 🎯 MVP

**Goal**: Provide a working global-only FWA baseline from the existing M3 and SEN checkpoints.

**Independent Test**: With `STYLE_VARIANT="global"`, smoke and full-batch preflight produce logits `[222,B,81]`, finite loss/gradients, three `[B,32,1,1]` biases, and a strict save/reload under the global contract.

### Implementation for User Story 1

- [X] T006 [US1] Implement the global-only path in `StyleBridge` and `FWAJointModel` in code cell 9 of `notebook/train-fwa.ipynb`: temporal-mean SEN style `[B,256]`, Bridge `256→256→128`, and three independent `128→32` adapter biases broadcast as `[B,32,1,1]`.
- [X] T007 [US1] Update preflight and strict model roundtrip in code cell 13 of `notebook/train-fwa.ipynb` to assert the global bias shapes, report `STYLE_VARIANT`, and reconstruct the selected global model for reload.

### Validation for User Story 1

- [ ] T008 [US1] Run `MODE="smoke"` and `MODE="preflight"` for the global variant in `notebook/train-fwa.ipynb`; confirm the output shape, finite CTC loss/gradients, expected bias shapes, and global-specific run directory before full training.

**Checkpoint**: Global-only can be validated and resumed without local-style modules or Connection 2 checkpoints.

---

## Phase 4: User Story 2 - Train with Connection 2 global and local style (Priority: P2)

**Goal**: Add the requested local style method while preserving global style and the shared training protocol.

**Independent Test**: With `STYLE_VARIANT="connection2_tau3"`, smoke and full-batch preflight produce logits `[222,B,81]`, finite loss/gradients, three biases aligned to widths 1751/875/875, and a strict save/reload under the Connection 2 contract.

### Implementation for User Story 2

- [X] T009 [US2] Implement the Connection 2 path in `StyleBridge` in code cell 9 of `notebook/train-fwa.ipynb`: form `[h(t−3),h(t),h(t+3)]`, repeat the nearest boundary feature, transform global `256→256→128` and local `768→256→128` independently, concatenate to 256D, then apply three `256→32` adapters and linearly align to CNN widths 1751/875/875.
- [X] T010 [US2] Update preflight and strict model roundtrip in code cell 13 of `notebook/train-fwa.ipynb` to assert Connection 2 adapter widths, record `tau=3`, and reconstruct the selected Connection 2 model for reload.

### Validation for User Story 2

- [ ] T011 [US2] Run `MODE="smoke"` and `MODE="preflight"` for `connection2_tau3` in `notebook/train-fwa.ipynb`; confirm the output shape, finite CTC loss/gradients, three expected adapter widths, tau metadata, and a run directory distinct from global.

**Checkpoint**: Both variants pass their own shape, gradient, and checkpoint roundtrip gates.

---

## Phase 5: User Story 3 - Compare reproducible runs (Priority: P3)

**Goal**: Compare each style run under the same data, source checkpoints, and training protocol without using test for model selection.

**Independent Test**: Inspect both run manifests and histories; confirm shared dataset/source/config fields, distinct style identities and output paths, validation CER/WER for each run, and test metrics only after a matching checkpoint lock.

### Implementation for User Story 3

- [X] T012 [US3] Ensure `run_manifest.json` and per-epoch `history.json` in code cell 15 of `notebook/train-fwa.ipynb` preserve style identity, common training settings, dataset fingerprint, both source hashes, train/validation loss, validation1 CER/WER, and selected checkpoint metadata.
- [X] T013 [US3] Preserve the style-specific checkpoint-lock and final-test contract checks in code cell 17 of `notebook/train-fwa.ipynb`; use the matching variant's locked `best.pt` and keep test disabled until validation selection is complete.
- [X] T014 [P] [US3] Update `specs/002-iam-fwa-style-variants/quickstart.md` with the implemented config names, output directory examples, cross-run manifest/history comparison steps, and expected adapter shapes for both variants.

**Checkpoint**: The two completed runs can be compared using saved histories/manifests; final test remains isolated to locked checkpoints.

---

## Phase 6: Polish & Cross-Cutting Validation

**Purpose**: Catch notebook/documentation drift before full 400-epoch runs.

- [X] T015 Validate JSON structure and parse every code cell in `notebook/train-fwa.ipynb`; check `notebook/README.md`, `specs/001-iam-english-reproduction/contracts/notebook-run-config.md`, `specs/001-iam-english-reproduction/quickstart.md`, and `specs/002-iam-fwa-style-variants/quickstart.md` for consistent variant names, batch 16/4, and the IAM provenance caveat.

## Phase 7: Two-GPU Kaggle Execution

**Purpose**: Run both FWA variants over the user's two Kaggle T4 GPUs without changing the global batch sizes or checkpoint identity semantics.

- [X] T016 Update `notebook/train-fwa.ipynb`, the FWA contracts, and run instructions for `GPU_IDS=[0,1]`; use a batch-first output wrapper for DataParallel gather, restore CTC `[T,B,C]`, preserve base-model checkpoint keys, assert observed preflight shards of 8/8, and record both GPUs plus per-device memory. Explicitly document the per-GPU BatchNorm batch-size difference.
- [ ] T017 On Kaggle, run `MODE="smoke"` and `MODE="preflight"` for `global`, then repeat for `connection2_tau3`; require a 16-sample train batch split 8/8, validation batch split 2/2, finite gradients/loss, expected style shapes, strict base-model checkpoint roundtrip, and memory output from GPUs 0 and 1 before training.

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No code dependency; T001 and T002 can proceed in parallel because they update separate documents.
- **Foundational (Phase 2)**: Depends on the approved contract. T003 → T004 → T005 are sequential because they update the same notebook config/training contract path.
- **User Story 1 (Phase 3)**: Depends on Phase 2; establishes and validates the global baseline.
- **User Story 2 (Phase 4)**: Depends on Phase 2 and follows US1 implementation because both Bridge paths live in the same notebook cell and should not be edited concurrently.
- **User Story 3 (Phase 5)**: Depends on both variants so its comparison covers their actual manifests, histories, and locks. T014 is documentation-only and can be done in parallel with notebook changes.
- **Polish (Phase 6)**: Depends on all intended story work and documentation updates.

### User Story Dependencies

- **US1 (P1)**: Depends on shared configuration; independently provides the global baseline.
- **US2 (P2)**: Depends on shared configuration; implementation follows US1 because the same Bridge code cell is edited, but its preflight is independently verifiable.
- **US3 (P3)**: Depends on US1 and US2 outputs; comparison requires both style runs and their locked checkpoints before test comparison.

### Parallel Opportunities

- T001 and T002 can run in parallel.
- T014 can run in parallel with notebook implementation because it changes the feature quickstart only.
- Notebook code-cell edits T003–T013 should be serial to avoid conflicting edits to `notebook/train-fwa.ipynb`.
- Run the two Kaggle preflights in separate sessions or sequentially; do not run both on the same GPU at once.

## Parallel Example: Setup Documentation

```text
Task: T001 synchronize the shared run-config contract in specs/001-iam-english-reproduction/contracts/notebook-run-config.md
Task: T002 update FWA instructions in notebook/README.md and specs/001-iam-english-reproduction/quickstart.md
```

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Complete Setup and the shared configuration foundation.
2. Implement the global-only path and its branch-specific preflight.
3. Validate the global variant on Kaggle before any long training run.
4. The global-only MVP is useful as a baseline; the full requested deliverable additionally requires US2 Connection 2.

### Incremental Delivery

1. Align docs and establish variant-specific config/run contracts.
2. Deliver and preflight the global-only baseline.
3. Add and preflight Connection 2 with tau 3.
4. Verify both run histories/manifests share the comparison protocol and keep checkpoint locks/test evaluation isolated.
5. Train each variant toward 400 total epochs only after its own preflight passes.

## Notes

- `[P]` tasks operate on separate files and have no dependency on unfinished tasks.
- Preflight tasks are required by the feature spec; they do not represent paper results.
- No automated test suite or extra dependency is introduced.
- Keep `external/Fast-Writer-Adaptation/` unchanged; its IAM code is global-only and its legacy validation path has known issues documented in `docs/PAPER_CODE_AUDIT.md`.
