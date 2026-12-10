# Preprocessing Inspection Demo Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add a separate demo that detects the uploaded image's lines and shows each crop, its exact model input tensor, and OCR output.

**Architecture:** Add an inspectable preprocessing/inference seam to `NotebookOCR` so inference and preview share one pixel array. Add an API endpoint that uses existing line detectors and returns a result per crop, then add `/inspect` as a separate React page while leaving `/` intact.

**Tech Stack:** Python 3.12, FastAPI, Pillow, NumPy, PyTorch, React, TypeScript, Vite.

**Spec:** `docs/superpowers/specs/2026-12-10-preprocessing-inspection-demo.md`

## Global Constraints

- Keep existing line/page demo behavior at `/`.
- Provide a direct single-line mode and a multi-line mode that uses the selected existing detector; default to multi-line mode.
- Let inspection inference select black (`0.0`) or white (`1.0`) padding. White is the benchmark default.
- Each preview must be derived from the same `124×1751` array that was passed to the selected model.
- Keep upload validation, model selection, provider errors, and session-only image handling consistent with the existing app.
- Do not add or run tests as part of this change.

## Review Focus

- A one-line upload yields one result card; a page yields one card per crop in reading order.
- Missing detector/model and no-lines responses surface the existing error messages.
- A single model failure remains local to that line while its processed preview and successful sibling results remain visible.
- The selected padding color and white strokes in the preview match the actual model input array without lossy encoding.
- Large images remain subject to the existing 25 MB upload limit.

---

### Task 1: Expose the prepared model input

**Files:**
- Modify: `src/lab3/ocr_model.py`

**Interfaces:**
- Produces: `NotebookOCR.prepare_input(image: Image.Image) -> np.ndarray` and `NotebookOCR.transcribe_prepared(pixels: np.ndarray) -> str`.
- `NotebookOCR.__call__` uses these methods so normal transcription still uses one prepared array.

- [x] Move image preparation and prepared-array decoding behind these methods without changing model output behavior.

### Task 2: Add an image inspection API

**Files:**
- Modify: `src/lab3/app.py`

**Interfaces:**
- Produces: `POST /api/inspections?mode=<single|multiple>&segmenter=<azure|ocr-space>&model=<id>` returning ordered lines with source box, source image/crop preview, lossless model-input PNG data URI, exact T/B/L/R padding, and transcript or line error. `segmenter` is optional in `single` mode.
- Uses: existing upload parser, detector registry, `PageLayout`, model catalog, and `NotebookOCR` prepared-input methods.

- [x] Add inspection response models and PNG tensor-preview encoding.
- [x] In single-line mode, preprocess and recognize the decoded image directly; in multi-line mode, segment once and process each crop while retaining previews for failed lines.
- [x] Add `/inspect` as a static frontend entry route.

### Task 3: Add the separate inspection UI

**Files:**
- Create: `frontend/src/InspectionDemo.tsx`
- Modify: `frontend/src/App.tsx`
- Modify: `frontend/src/api.ts`
- Modify: `frontend/src/messages.ts`
- Modify: `frontend/src/styles.css`
- Modify: `frontend/src/main.tsx`

**Interfaces:**
- Produces: a linked `/inspect` page with upload, single/multi-line mode, optional detector and model selectors, one result card per input line, source image/crop, exact preprocessed preview, and transcript/error.
- Keeps: the existing `/` experience.

- [x] Add API types and an upload method for the inspection endpoint.
- [x] Add a single-line/multi-line selector; direct mode skips line detection and multi-line mode uses the selected detector.
- [x] Add a black/white padding selector to inspection and report the selected color with exact T/B/L/R amounts.
- [x] Add the inspection page using existing theme/language preferences and error translations.
- [x] Add links between the original demo and inspection page and the required responsive styles.

## Build checks

- `uv run python -m compileall src/lab3` — passed.
- `npm run build` in `frontend/` — passed.
- No test suite was added or run.
