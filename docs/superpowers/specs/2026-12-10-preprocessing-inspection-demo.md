# Preprocessing Inspection Demo

## Intent

Add a separate demo page that makes the image path into OCR visible. A user uploads one image and sees the line crops, the exact preprocessed model inputs, and the recognized text for each line.

## Goals

- Keep the current demo available and unchanged at `/`.
- Add `/inspect` with one-image upload, model selection, and an input-mode selector.
- In single-line mode, send the full decoded image directly to preprocessing and recognition.
- In multi-line mode, automatically detect lines through the selected existing detector (OCR.space or Azure) and show one result per crop in reading order. This remains the default mode.
- For each line, show its source crop, the exact preprocessed tensor sent to the selected local model, the exact padding on all four sides, and that model's transcript or line-specific error.
- Let the user choose black (`0.0`) or white (`1.0`) padding for inspection inference and show the chosen color with the exact T/B/L/R padding amounts.
- Keep preprocessing in the model path authoritative: create the preview from the same pixel array used for inference, with shape `124×1751`.
- Keep images transient in memory and retain current upload and remote-service behavior.

## Non-goals

- Change the existing demo's line/page workflow.
- Add a new segmentation algorithm or a text-line-count heuristic.
- Persist uploaded images, crops, tensors, or transcripts.

## Approaches

- **Extend the current result screen:** less UI code, but mixes diagnostic output into the standard demo.
- **Add a separate `/inspect` page (selected):** preserves the existing demo and provides a focused view for crop, model input, and output. Reuses current model and segmentation services.

## Flow and interfaces

1. The user uploads one JPG/PNG, selects single-line or multi-line mode, chooses the padding color and OCR model, and starts inspection. Multi-line mode also uses the selected existing detector.
2. `POST /api/inspections` either uses the full image as one line or segments it with the selected detector. Multi-line mode returns an error when the detector fails or finds no lines.
3. For every input line, `NotebookOCR` prepares pixels with the selected padding color and T/B/L/R amounts once, exposes those same pixels for a lossless preview, and recognizes from them. A line failure does not hide that line's preprocessing preview or other lines' results.
4. The page displays one result card per detected crop with the crop, `124×1751` model input, and transcript/error.

The detector receives the uploaded image according to the existing provider configuration, so `/inspect` must show the same remote-upload notice as page mode. The model input preview is a lossless grayscale PNG; pixel value `0` displays black and `1` displays white.

## Constraints

- Use the existing size/format validation, model catalog, detector catalog, `PageLayout` crop order, and `preprocess_for_inference` behavior.
- Use the exact prepared array for both the preview and model inference; do not preprocess twice on the production model path.
- The current model input canvas is `(124, 1751)`.
- Inference defaults to the benchmark transform: inverted grayscale, downsize only when needed, and centered white padding (`1.0`). Inspection can use black padding for comparison.
- Preserve per-line error isolation and keep all image data request-scoped.
