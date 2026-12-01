# Implementation Plan: English Handwritten Note Transcription

**Branch**: `002-english-note-transcription` | **Date**: 2026-12-02 | **Spec**: [spec.md](./spec.md)

**Input**: Feature specification at `specs/002-english-note-transcription/spec.md`.

## Summary

Build a no-login, same-origin web application for ordered batches of up to 10 pre-cropped English handwriting images. The browser owns the temporary batch and sends one image per request to a first-party Python service; the service validates it and invokes a local HTR adapter. Each response updates only its matching item. Edited text, previews, uploads, and transcripts are not kept as durable application data and are cleared when the page session ends.

The repository currently has only the starter `lab3` package; the local `external/Fast-Writer-Adaptation/` directory has no source or checkpoint. The implementation must restore or otherwise provide a runnable local HTR model and a reproducible checkpoint before OCR acceptance can pass. The referenced upstream pipeline is a candidate, not a runnable dependency in this checkout. The feature is an application (Option 1) while `docs/PLAN.md` currently assumes Option 2; confirm course-deliverable alignment before treating this feature as a replacement for the planned model-improvement work.

## Technical Context

**Language/Version**: Python 3.12+ for the service; browser-native HTML, CSS, and JavaScript modules.

**Primary Dependencies**: FastAPI, Uvicorn, `python-multipart`, and Pillow. A PyTorch-backed local HTR adapter and its model dependencies are required once the model source and checkpoint are restored. Use pytest and HTTPX for service/API tests; neither is configured in the starter project yet.

**Storage**: No database, object storage, or durable upload directory. Browser state stays in page memory. Each request uses a temporary upload object that is closed after inference; the selected model checkpoint is read-only local configuration and is not user data.

**Testing**: Add pytest unit and API tests under `tests/`; use an injected fake transcriber for deterministic request/state tests and a separate smoke check with a real local checkpoint. The project currently has no test suite or test command.

**Target Platform**: A modern browser served from the same FastAPI origin; local development binds to `127.0.0.1`. The service loads a first-party local model and does not call a third-party recognition API.

**Project Type**: Single Python web application with static browser assets, one stateless per-image HTTP endpoint, and a local inference adapter.

**Performance Goals**: No total completion-time target. Show each image's queued/processing/error/complete state and render a result as soon as that image's request finishes. Start with one active inference request per service process to bound model and upload memory; queued items remain visible and are processed in order.

**Constraints**: No sign-in; no third-party OCR; maximum 10 images per page session; JPEG/JPG or PNG only; maximum 25,000,000 bytes per image (decimal MB interpretation); no image/transcript persistence or restore after refresh/navigation; Vietnamese interface and English handwriting input; no numeric recognition-accuracy threshold.

**Scale/Scope**: One local user and one in-memory page session at a time; at most 10 image items per session. A batch has a theoretical maximum selected payload of 250,000,000 bytes, so transmit and infer one image at a time rather than posting the whole batch as one body.

## Constitution Check

The constitution file still contains template placeholders rather than ratified project principles, so it defines no enforceable gates. The plan follows the active repository guidance: keep local adaptations in `src/lab3/`, use type hints and reproducible configuration, and add tests for changed data/model paths. No constitution violation is identified.

**Gate result: PASS**, with two recorded risks: a runnable local HTR model/checkpoint is absent, and `docs/PLAN.md` currently assumes Option 2 while this feature describes an Option 1 application.

## Project Structure

### Documentation (this feature)

- `plan.md` — this implementation plan.
- `research.md` — architecture and technology decisions.
- `data-model.md` — transient batch and image-item state.
- `contracts/openapi.yaml` — per-image transcription HTTP contract.
- `quickstart.md` — local run and acceptance-validation guide.
- `tasks.md` — created later by `$speckit-tasks`.

### Source Code (repository root)

- `src/lab3/app.py` — FastAPI app and static page serving.
- `src/lab3/api/transcriptions.py` — single-image request validation and response mapping.
- `src/lab3/services/image_validation.py` — byte-size, format, and decode checks.
- `src/lab3/services/transcriber.py` — typed transcriber interface and service errors.
- `src/lab3/services/fwa_transcriber.py` — local adapter for the restored/approved HTR model and checkpoint.
- `src/lab3/web/index.html`, `app.css`, `app.js` — accessible Vietnamese UI shell and module wiring.
- `src/lab3/web/batch_state.js` — ordered in-memory item state and clear-on-pagehide lifecycle.
- `src/lab3/web/upload_ui.js` — file selection, preview, upload queue, and per-item status.
- `src/lab3/web/transcript_editor.js`, `text_actions.js` — independent edits, copy, and TXT export.
- `src/lab3/web/retry_ui.js` — retry only the selected failed item.
- `tests/unit/` — image validation and batch/state behavior tests.
- `tests/api/` — upload contract, error mapping, and no-persistence tests.
- `tests/integration/` — opt-in smoke test requiring an explicitly configured local checkpoint.

**Structure Decision**: Keep one project and one same-origin service because the repository is a Python package with no existing frontend build. Serve static browser assets from the application; isolate HTR behind a local adapter so missing or replaced model code does not change the HTTP/UI contract. Keep any restored research source under `external/` as reference material and put practical adaptations in `src/lab3/`.

## Complexity Tracking

No constitution violations require justification. The single-service layout avoids a separate frontend package, authentication service, database, or job store.
