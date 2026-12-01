# Research: English Handwritten Note Transcription

**Date**: 2026-12-02
**Feature**: `002-english-note-transcription`

## Decisions

### 1. Use one same-origin Python web application

**Decision**: Serve a small browser UI from FastAPI and keep the API and static assets in the existing `src/lab3/` package. Use browser-native HTML/CSS/JavaScript instead of introducing a separate frontend build system.

**Rationale**: The repository is currently a Python 3.12 package with no frontend, service, or database dependencies. One app keeps local startup and request routing simple and lets the app run on loopback for the course prototype. It also avoids cross-origin configuration for uploads and clipboard use.

**Alternatives considered**: A separate React/Vite application would add a second package and build pipeline without an existing need for it. Browser-only model inference would require converting the paper model and decoder to a browser-compatible runtime; the repository has no such artifact. A hosted third-party OCR API conflicts with FR-012.

### 2. Keep batch order and editing state in the browser; send one image per request

**Decision**: The browser creates one stable item per selected file and keeps their original order, preview URL, status, and edited transcript in memory. Send one image per multipart request to `POST /api/transcriptions`; match each response to its initiating item. Start with one active inference request per service process and queue the remaining items in the browser. Retrying sends only the failed item's original `File` again.

**Rationale**: Independent requests let the UI show each result as soon as it completes and isolate errors, even when the service processes them sequentially. The single active request bounds upload/model memory until the local model and hardware are measured. The browser can build copy and TXT output from the latest edited values without adding a server-side batch/session database. Stable client item IDs preserve duplicate filenames as separate items.

**Alternatives considered**: One endpoint request for the entire batch would couple errors and delay partial results. Server-side job IDs and polling would require persistent or session storage that the spec does not request. Unbounded parallel uploads could create up to 250 MB of in-flight file payloads before model memory is counted.

### 3. Use a first-party local HTR adapter, with model readiness as a prerequisite

**Decision**: Define a typed local `Transcriber` boundary and an adapter for the project's HTR model. Do not call a third-party recognition service. Return a per-image `model_unavailable` error when no approved local checkpoint is configured; do not substitute fake text.

**Rationale**: The official upstream repository describes a PyTorch IAM HETR pipeline with a backbone, writer-style extractor, and adaptation stage ([upstream repository](https://github.com/Wukong90/Fast-Writer-Adaptation), [README](https://github.com/Wukong90/Fast-Writer-Adaptation/blob/main/README.md)). However, the current checkout's `external/Fast-Writer-Adaptation/` directory is empty and no checkpoint is present. `docs/PAPER_CODE_AUDIT.md` also records blockers in the referenced implementation, so it cannot be treated as a ready inference engine. Restore/repair or replace the local model path and produce a reproducible checkpoint before the real-model smoke test; keep the API and UI testable with an injected fake transcriber until then.

**Alternatives considered**: Cloud OCR violates the privacy constraint. A handwritten placeholder that returns canned recognition would falsely imply that the feature works. A new model from scratch is not selected because the feature is part of the repository's handwritten-text recognition project and an upstream reference is available.

### 4. Keep session data transient and prevent durable copies

**Decision**: Do not write image bytes or transcripts to a database, localStorage, sessionStorage, IndexedDB, service-worker cache, or application upload directory. Use object URLs for previews and revoke them when cleared. On pagehide, abort pending browser requests where possible and clear the item state; if the browser restores the page from its back/forward cache, ensure the restored UI is empty. Close each server upload in a `finally` path and do not log image bytes or transcript text.

**Rationale**: This directly implements FR-013. Browser object URLs can reference the user's selected File and should be revoked when no longer needed ([MDN File API](https://developer.mozilla.org/en-US/docs/Web/API/File_API/Using_files_from_web_applications)). The pagehide event runs when history navigation hides the page ([MDN pagehide](https://developer.mozilla.org/en-US/docs/Web/API/Window/pagehide_event)). FastAPI `UploadFile` uses a spooled temporary file that may roll over from memory to disk, so request cleanup must close it after inference ([FastAPI file uploads](https://fastapi.tiangolo.com/tutorial/request-files/)). This temporary request handling is not a history or durable user-data store.

**Alternatives considered**: Browser storage would allow refresh recovery, which the user rejected. Durable server upload storage is unnecessary for single-image synchronous inference and would expand privacy obligations.

### 5. Enforce both per-file and HTTP request limits; verify decoded content

**Decision**: Interpret the clarified 25 MB cap as 25,000,000 bytes per file. Reject a larger file before inference and enforce the same limit server-side. Configure the request-body limit slightly above the file cap for multipart boundaries/headers, permit one file per request, and validate the decoded image format rather than trusting its filename or supplied MIME type. Close the upload on every response path.

**Rationale**: FastAPI's request-body limit applies to the entire multipart body and is unlimited if no limit is set; its upload parser can also limit file counts ([FastAPI request body limits](https://fastapi.tiangolo.com/advanced/request-body-limits/)). `UploadFile.size` is based on the received content. Client checks improve feedback, while server checks enforce the contract. Pillow decode/verification distinguishes valid JPEG/PNG bytes from renamed or corrupt files.

**Alternatives considered**: A client-only cap is bypassable. A single 250 MB batch request makes request limits and partial failure handling harder. Trusting only an extension or MIME header does not establish the actual file format.

### 6. Use explicit item-level status, structured errors, and accessible updates

**Decision**: Model each item as queued, processing, complete, or error. Return a stable `{code, message}` error object with HTTP status codes for oversized, unsupported, unreadable/empty, unavailable-model, and inference failures. Keep status text next to each image and announce concise progress changes to assistive technology; use the latest edited transcript for copy and TXT.

**Rationale**: This maps directly to the three user stories and keeps failed items independent. Clipboard writing can fail or be unavailable outside secure contexts, so the UI must show success/failure feedback ([MDN Clipboard writeText](https://developer.mozilla.org/en-US/docs/Web/API/Clipboard/writeText)). A `role=status` region is a W3C-described way to expose dynamic status messages ([WCAG status messages](https://www.w3.org/WAI/WCAG22/Understanding/status-messages.html)).

## Project Alignment Risk

`docs/PLAN.md` currently assumes the group selected Option 2 (model/pipeline improvement). It describes Option 1 as an application that needs to be working and measured against an existing solution. This feature plan follows the explicit transcription-app spec, but the team should confirm whether it replaces or supplements the course's Option 2 deliverable. If it is the course deliverable, add the required comparison/evaluation to the course plan before implementation; no recognition-accuracy threshold was added to this feature spec.

## Governance and Testing Notes

`.specify/memory/constitution.md` is still the untouched placeholder template, so it contributes no ratified principles. Repository guidance says there is no configured test command and asks new tests to live in `tests/`; the plan therefore proposes pytest unit/API coverage plus a checkpoint-dependent smoke test. No tests were run during planning.
