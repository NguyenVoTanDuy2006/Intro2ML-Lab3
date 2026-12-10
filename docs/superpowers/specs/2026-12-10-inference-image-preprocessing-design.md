# Inference Image Preprocessing Design

## Intent

Improve line images at inference by fitting them to the model canvas, then make the inverted image background black with strong contrast. Keep the notebook-matching `preprocess()` behavior available for training parity.

## Goals

- Add a separate inference preprocessing path used by the `NotebookOCR` inference wrapper.
- Fit every source image inside the model canvas `(height=124, width=1751)` with `scale = min(124 / source_height, 1751 / source_width)`. The same rule scales small images up and oversized images down while preserving aspect ratio; no source pixels are cropped.
- After resizing, apply Otsu thresholding to the image content before padding. Values at or below the threshold become `0.0` (black background); values above become `1.0` (white strokes). Skip thresholding when the resized content is constant.
- Center the resized image and pad the remaining space with the existing tensor value `1.0`.
- Preserve the current grayscale inversion, `float32` output, and checkpoint-specific interpolation behavior where practical.
- Produce reviewable previews for every image in `sample/`, including dimensions and padding. Identify the page-sized image as unsuitable for direct line recognition.

## Non-goals

- Change the training notebook transform or the existing notebook-parity `preprocess()` contract.
- Add page segmentation, deskew, denoising, or learned super-resolution.
- Commit the sample images or generated preview artifacts.

## Approaches

- **Change the shared `preprocess()` behavior:** smaller images would scale up, but this would break its current notebook-parity contract and blur the distinction between training and inference.
- **Add an inference-only transform (selected):** retain the current function and its parity contract; route model inference through a new fit-and-pad transform. This matches the requested test-time behavior while keeping the training reference stable.

## Constraints and implementation choices

- The model input remains `(1, 124, 1751)` and uses the existing normalized polarity and padding value.
- Inference contrast is binary after thresholding; padding remains `1.0` and is not included when computing the threshold.
- Resizing is deterministic and geometric; no generated detail is introduced.
- Previews are disposable files outside the repository. The full-page sample will be shown through the line-model canvas for comparison, with a note that normal page mode should segment it into lines first.

For example, a `960×1436` page image becomes approximately `83×124`, then receives horizontal padding to reach width `1751`. This demonstrates the line-model transform only; normal page mode should segment the page into lines first.

## Verification

- Inspect the generated previews for the three line samples and one page sample.
- Do not alter or run the training-parity tests as part of this change unless separately requested.
