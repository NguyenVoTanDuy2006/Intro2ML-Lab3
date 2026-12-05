# Quickstart: English Handwritten Note Transcription

## Prerequisites

- Python 3.12 or newer, uv and Node.js.
- For successful recognition, use a local `best.pt` from a train-mode OCR run of `notebook/train-ocr.ipynb`. The checkout does not include trained weights.

## Start the local application

From the repository root in PowerShell:

    uv sync --extra ocr
    npm.cmd --prefix frontend ci
    npm.cmd --prefix frontend run build
    $env:LAB3_HTR_CHECKPOINT = 'D:\models\best.pt'
    uv run --extra ocr uvicorn lab3.app:app --host 127.0.0.1 --port 8000

Open `http://127.0.0.1:8000`. If the local checkpoint is absent or cannot load, uploads should show a per-image model-unavailable error; the UI itself should remain available.

## End-to-end validation scenarios

1. Select three valid images (mixed JPEG and PNG) in a known order. Verify that one item per image appears in that order, previews show immediately, and each item transitions independently to a transcript or its own error.
2. Edit the second transcript, copy that item, then copy all completed items. Confirm both copy actions use the latest edited text and retain the original order.
3. Download TXT for a batch with a pending or failed item. Confirm the file has exactly one line per accepted image, preserves order, and leaves the pending/failed line empty.
4. Fail one image while another transcript has been edited. Retry only the failed item and confirm other text and order remain unchanged.
5. Add an 11th image to a full batch. Confirm it is rejected with the start-a-new-batch message and the existing 10 items remain unchanged.
6. Select an image larger than 25,000,000 bytes together with a valid image. Confirm the large image is rejected with the size limit and the valid image continues.
7. Select an unsupported or corrupt file. Confirm it is identified separately and does not prevent valid images from completing.
8. Leave the page or refresh while results exist. Confirm the restored page is empty and no image/transcript can be recovered.
9. Verify the service makes no recognition request to a third-party host and writes no image or transcript to durable storage or logs.

## Automated checks

- Run `uv run pytest` for image-size and format validation, OCR response handling with a fake transcriber, and isolation between requests.
- Run `npm.cmd --prefix frontend run typecheck` and `npm.cmd --prefix frontend run build` to check the frontend.
- To validate real OCR, repeat the browser scenarios with a trained local checkpoint and record the checkpoint, device and sample image.

## Expected result

Every accepted item produces a non-empty editable transcript or a clear item-specific error. A numerical recognition accuracy threshold is not part of this feature's acceptance criteria. The browser remains responsive to each completed response without waiting for the entire batch.
