# Inference Image Preprocessing Implementation Plan

This plan records the earlier inference transform. Inference now uses the benchmark transform with inverted grayscale, downsize only when needed, and white padding by default.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make inference resize every input to fit the model canvas while preserving aspect ratio, then center-pad it, and show the result for all files in `sample/`.

**Architecture:** Preserve the existing notebook-parity `preprocess()` function. Add `preprocess_for_inference(image: Image.Image, *, senocr: bool = False) -> np.ndarray` using the same polarity and checkpoint-specific interpolation, fit scaling for both upscaling and downscaling, Otsu thresholding on content before padding, and black (`0.0`) inference padding. Route `NotebookOCR.__call__` through the inference function.

**Tech Stack:** Python, NumPy, scikit-image, Pillow, ImageMagick for preview composition.

**Spec:** `docs/superpowers/specs/2026-12-10-inference-image-preprocessing-design.md`

## Global Constraints

- Keep model canvas `(height=124, width=1751)`.
- Keep grayscale inversion; use black (`0.0`) center padding in inference while preserving `preprocess()` and its notebook padding value `1.0`.
- Apply Otsu threshold only to resized content; values at or below threshold become `0.0`, values above become `1.0`; skip it for constant content.
- Keep `preprocess()` behavior aligned with the training notebook parity contract.
- Do not crop image pixels or introduce generated detail.
- Do not alter or run tests; the requested review artifact is the per-sample preview.

## Review Focus

- Small, wide line image (`621×66`): scale up to height 124, retain aspect ratio, pad horizontally; inspect `_xUsxFA5.jpg` preview.
- Small lines near model height (`960×83`, `960×84`): scale to height 124 and inspect centered padding; inspect `v09Uy-XV.jpg` and `YKxahEd0.jpg` previews.
- Tall page image (`960×1436`): scale down to height 124, pad widely, and label as a page that should normally go through page segmentation; inspect `i5oF3ETD.jpg` preview.
- Exact or near-canvas dimensions: keep output within `(124,1751)` and distribute odd padding with the extra pixel on bottom/right.
- Both checkpoint paths: retain their existing resize interpolation options and return `float32` arrays in the same value range.
- Contrast threshold: exclude padding from Otsu calculation and keep padding black after thresholding the content.

---

### Task 1: Add inference-only fit and pad preprocessing

**Files:**
- Modify: `src/lab3/ocr_model.py`

**Interfaces:**
- Consumes: `IMAGE_SIZE`, existing `resize`, and `preprocess(image, *, senocr=False)`.
- Produces: `preprocess_for_inference(image: Image.Image, *, senocr: bool = False) -> np.ndarray` with output shape `(124, 1751)`.

- [x] Add an inference transform that computes `scale = min(124 / source_height, 1751 / source_width)` for every input; round resized dimensions to the nearest integer, clamp each to `[1, canvas_dimension]`, apply Otsu thresholding to resized content (skip constant content), and center-pad with `0.0`.
- [x] Preserve the existing `preprocess()` implementation and its notebook-parity behavior.
- [x] Change `NotebookOCR.__call__` to build its tensor from `preprocess_for_inference(image, senocr=self.senocr)`.

### Task 2: Produce and inspect sample previews

**Files:**
- Create disposable outputs under: `/tmp/lab3-inference-preprocess-preview/`
- Inputs: `sample/_xUsxFA5.jpg`, `sample/v09Uy-XV.jpg`, `sample/YKxahEd0.jpg`, `sample/i5oF3ETD.jpg`

**Interfaces:**
- Consumes: `preprocess_for_inference()` and line-mode grayscale decoding.
- Produces: one model-input PNG per sample and a labeled contact sheet with source size, resized size, and padding.

- [x] Convert each sample to grayscale using the line-input path, apply the inference preprocessing function, and save the returned tensor as a grayscale PNG without extra gamma adjustment.
- [x] Compose a contact sheet that marks the full-page input as unsuitable for direct line recognition; inspect the individual previews and contact sheet with image viewing.
