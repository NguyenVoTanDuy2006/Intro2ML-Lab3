# Tasks: English Handwritten Note Transcription

**Input**: Design documents in specs/002-english-note-transcription/ (plan.md, spec.md, research.md, data-model.md, contracts/, quickstart.md).

**Prerequisites**: plan.md and spec.md; research.md and data-model.md; contracts/openapi.yaml.

**Tests**: Add pytest unit/API tests for image parsing and local model behavior as required by AGENTS.md and planned in plan.md. The browser journeys are validated using the independent criteria and quickstart.md; the local model smoke check requires a configured checkpoint.

**Organization**: Tasks are grouped by the three P1 user stories. US1 is the MVP and establishes the transcription item state used by US2 and US3.

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Add service dependencies and create the static web shell.

- [ ] T001 [P] Add FastAPI, Uvicorn, python-multipart, Pillow, and pytest/HTTPX development dependencies and include static web assets in pyproject.toml.
- [ ] T002 [P] Create the static application shell in src/lab3/web/index.html, src/lab3/web/app.css, and src/lab3/web/app.js.

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Establish shared configuration, the local recognizer boundary, same-origin app shell, and transient item state before story work begins.

- [ ] T003 [P] Add typed application settings in src/lab3/config.py for a 10-item batch, 25,000,000-byte per-image cap, a request-body cap above multipart overhead, and the LAB3_HTR_CHECKPOINT path.
- [ ] T004 [P] Define the typed local Transcriber interface and stable model/inference errors in src/lab3/services/transcriber.py; keep third-party recognition clients out of the interface.
- [ ] T005 Serve the static shell from a no-login, same-origin FastAPI application in src/lab3/app.py and expose dependency wiring for the local Transcriber.
- [ ] T006 [P] Implement the ordered in-memory item store in src/lab3/web/batch_state.js and clear it from src/lab3/web/app.js on pagehide; include unique item IDs, duplicate filenames as separate items, statuses queued/processing/complete/error, edited_text, retry count, and preview URL cleanup.

**Checkpoint**: Shared app/config/state contracts are ready; no user story may add persistent image or transcript storage.

---

## Phase 3: User Story 1 — Upload images and see transcripts (Priority: P1, MVP)

**Goal**: Upload a supported group without login, keep selection order, show previews and per-image status, and display a local recognition result or item-specific error as soon as it is ready.

**Independent Test**: With the local model available, select three valid JPEG/PNG images in a known order and one unreadable or unsupported image. Confirm immediate ordered previews, separate result/error states, no login, and successful items continuing independently. Also verify the 10-image and 25,000,000-byte limits and that no third-party recognizer is called.

### Tests for User Story 1

Write these tests first and confirm they fail for the missing implementation; use an injected fake recognizer for deterministic API checks.

- [ ] T007 [P] [US1] Add image validation tests for JPEG/JPG and PNG, corrupt content, actual decoded format, and the 25,000,000-byte inclusive limit in tests/unit/test_image_validation.py.
- [ ] T008 [P] [US1] Add API contract tests for one file per request, success, 413/415/422/503 error mapping, and no-login access using a fake Transcriber in tests/api/test_transcriptions.py.
- [ ] T009 [P] [US1] Add local Transcriber adapter tests with a fake model for one-time model loading, non-empty output, and model-unavailable errors in tests/unit/test_transcriber.py.

### Implementation for User Story 1

- [ ] T010 [P] [US1] Restore source-only upstream Fast-Writer-Adaptation files at commit 5e868b55eafb7acdfef915b995ffb827fc5b03bd under external/Fast-Writer-Adaptation/; exclude datasets and checkpoints and record provenance/license and deviations in docs/PAPER_CODE_AUDIT.md.
- [ ] T011 [US1] Repair the documented HTR inference blockers in external/Fast-Writer-Adaptation/configure/Preprocessing.py, external/Fast-Writer-Adaptation/model/model.py, and external/Fast-Writer-Adaptation/test.py; document every local change in docs/PAPER_CODE_AUDIT.md.
- [ ] T012 [US1] Locate or produce an approved local HAM+Vis checkpoint from approved IAM data; keep data outside commits, add models/local/ to .gitignore, select the checkpoint on validation data only and never tune on test, and record dataset, writer split, seed, checkpoint path, CER, and WER in docs/TRANSCRIBER_SETUP.md.
- [ ] T013 [US1] Implement the first-party checkpoint-loading adapter in src/lab3/services/fwa_transcriber.py; load the model once, convert one validated image into a transcript, and return a model-unavailable error when LAB3_HTR_CHECKPOINT is missing or invalid.
- [ ] T014 [P] [US1] Implement server-side image validation in src/lab3/services/image_validation.py for JPEG/JPG or PNG content, files no larger than 25,000,000 bytes, and unreadable/corrupt images.
- [ ] T015 [US1] Implement POST /api/transcriptions in src/lab3/api/transcriptions.py for exactly one image per multipart request; enforce the request-body limit, use the validator and Transcriber, map contract errors, close UploadFile on every path, and avoid logging file contents or transcript text.
- [ ] T016 [P] [US1] Implement ordered file selection, immediate previews, one-at-a-time upload queue, and per-item queued/processing/error/complete rendering in src/lab3/web/upload_ui.js and src/lab3/web/app.css; reject an 11th item and files above 25,000,000 bytes, while retaining unsupported selections as item-specific errors.
- [ ] T017 [US1] Wire upload_ui.js to POST /api/transcriptions from src/lab3/web/app.js; update each item as its own response arrives without waiting for the whole group and preserve other items when one request fails.

**Checkpoint**: US1 works independently with the local model and all input/error boundaries; the browser and service retain no durable user data.

---

## Phase 4: User Story 2 — Edit, copy, and export in image order (Priority: P1)

**Goal**: Let the user correct individual transcripts, copy one or all completed transcripts, and download TXT with one line for every accepted image.

**Independent Test**: Transcribe at least three images, edit the second, copy it and all completed results, then download TXT. Verify the latest edits and original order; with pending/error items, copy-all omits them and TXT preserves their positions as blank lines.

### Implementation for User Story 2

- [ ] T018 [P] [US2] Implement per-item transcript editing in src/lab3/web/transcript_editor.js; initialize edited_text from original_text and ensure editing one item leaves every other item unchanged.
- [ ] T019 [P] [US2] Implement copy-one, copy-completed-in-order, and TXT creation in src/lab3/web/text_actions.js; use edited_text, emit one line per accepted item with blank lines for queued/processing/error items, and report the meaning of blank lines.
- [ ] T020 [US2] Wire transcript_editor.js and text_actions.js into src/lab3/web/app.js and src/lab3/web/index.html; show clipboard success/failure and the no-text empty state accessibly.

**Checkpoint**: US2 can be validated against existing results without changing OCR output or item order.

---

## Phase 5: User Story 3 — Retry only a failed image (Priority: P1)

**Goal**: Retry one failed image without losing other transcripts, edits, positions, or results; keep the retry action available after repeated failures.

**Independent Test**: Use a batch with one failed item and at least one edited successful transcript. Retry the failed image twice, including one repeated failure, and verify only that item's status/result changes while all other text and order remain unchanged.

### Implementation for User Story 3

- [ ] T021 [P] [US3] Add visible error and retry-control styles in src/lab3/web/app.css with focus states for keyboard users.
- [ ] T022 [P] [US3] Implement item-specific retry handling in src/lab3/web/retry_ui.js; resend only the failed item's original File, increment its attempt_count, and preserve all other item fields and edited_text values.
- [ ] T023 [US3] Wire retry_ui.js through src/lab3/web/app.js so a repeated failure remains attached to the same item and the retry action stays available.

**Checkpoint**: US3 can be validated independently using a forced per-item failure; retries do not restart the batch.

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: Verify accessibility, privacy boundaries, all acceptance paths, and the measurable first-use outcome.

- [ ] T024 [P] Audit src/lab3/web/app.js, src/lab3/web/batch_state.js, and src/lab3/api/transcriptions.py for clear-on-navigation/refresh and back-forward-cache restore behavior, aborted requests where possible, revoked preview URLs, closed uploads, no persistent browser stores, no durable file writes, and no image/transcript logging.
- [ ] T025 [P] Add labeled controls, keyboard focus behavior, polite per-image status announcements, and responsive layout in src/lab3/web/index.html and src/lab3/web/app.css.
- [ ] T026 Run the scenarios in specs/002-english-note-transcription/quickstart.md against the local checkpoint and update that file with any corrected command or observed setup prerequisite.
- [ ] T027 Run the SC-004 first-use study with 10 first-time users and record whether at least 9 can upload five images, edit one transcript, and copy or download TXT within three minutes in docs/USABILITY_CHECK.md; address and rerun if the criterion fails.

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: T001 and T002 can start immediately and can run in parallel.
- **Foundational (Phase 2)**: Starts after Setup. T003, T004, and T006 can proceed in parallel; T005 needs the app shell and settings. All foundational tasks block user stories.
- **User Story 1 (Phase 3)**: Starts after Phase 2. T007–T009 are written first; T010 can proceed alongside those tests. Model repair/checkpoint/adapter follow in order. Image validation and browser upload UI can be developed independently, then T015/T017 integrate the server and browser.
- **User Story 2 (Phase 4)**: Starts after US1 because it needs completed item state and transcript rendering. T018 and T019 can run in parallel; T020 integrates them.
- **User Story 3 (Phase 5)**: Starts after US1 because it needs the item error and upload contract. T021 and T022 can run in parallel; T023 integrates retry handling. US2 and US3 module work can run in parallel after US1, but changes to the shared app bootstrap must be integrated sequentially.
- **Polish (Phase 6)**: Starts after all three stories; accessibility/privacy review can run in parallel, then quickstart and usability validation.

### User Story Dependencies

- **US1 (P1)**: Depends on Setup and Foundational; it is the MVP and establishes the ordered image-item state.
- **US2 (P1)**: Depends on US1's completed transcript state; independent of US3 after that.
- **US3 (P1)**: Depends on US1's error state and per-image API; independent of US2 after that.
- The course deliverable decision remains separate: docs/PLAN.md currently assumes a model-improvement direction. Before this app is counted as the course deliverable, the group must confirm whether it replaces or supplements that scope and add the comparison required by docs/PLAN.md if applicable.

### Parallel Execution Examples

- **Setup**: T001 and T002 edit independent files.
- **US1**: T007, T008, and T009 are separate test files and can be written together. After the tests exist, T014 (server image validation) and T016 (browser upload UI) can proceed in parallel; the local-model path T010–T013 remains sequential.
- **US2**: T018 (editor module) and T019 (copy/TXT module) use separate files and can proceed in parallel; T020 wires them afterward.
- **US3**: T021 (styles) and T022 (retry module) use separate files and can proceed in parallel; T023 wires retry after both are ready.

---

## Implementation Strategy

### MVP First

1. Complete Setup and Foundational phases.
2. Complete US1, including the local HTR checkpoint prerequisite and image/API validation.
3. Validate the independent US1 criteria and quickstart upload scenarios.
4. Add US2 editing/export, then US3 retry; both build on US1's item state.
5. Complete privacy, accessibility, and first-use validation before calling the feature done.

### Incremental Delivery

- Deliver US1 as the first usable increment: ordered uploads, previews, item-level transcription/error, and limits.
- Deliver US2 next for edits, copy actions, and TXT export.
- Deliver US3 next for isolated retries.
- Each increment retains the existing no-login, no-third-party-recognition, and session-only data constraints.

## Notes

- [P] means tasks use separate files and have no dependency on incomplete tasks.
- Every user-story task carries its [US1], [US2], or [US3] label.
- Automated tests are required for image parsing and model behavior by repository guidance; browser acceptance checks are listed in quickstart.md.
- Do not commit IAM data or model checkpoints unless the team explicitly decides they are intentional project artifacts.
- No task implements a third-party OCR fallback or persistent session history.
