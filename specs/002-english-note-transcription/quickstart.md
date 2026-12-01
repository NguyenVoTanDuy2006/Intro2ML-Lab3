# Quickstart: English Handwritten Note Transcription

## Prerequisites

- Python 3.12 or newer and uv.
- The implementation must add the planned FastAPI, Uvicorn, multipart, image-decoding, and test dependencies to the project environment.
- A runnable local HTR source tree and approved checkpoint are required for successful recognition. They are not present in the current checkout. Do not configure a third-party OCR key or endpoint.

## Start the local application

From the repository root in PowerShell:

    uv sync
    $env:LAB3_HTR_CHECKPOINT = 'D:\models\approved-local-htr-checkpoint.pth'
    uv run uvicorn lab3.app:app --host 127.0.0.1 --port 8000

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

## Automated checks to add during implementation

- Run `uv run pytest` for image-size/format validation, per-image API responses, structured error mapping, item isolation, and no-persistence behavior.
- Run a separately marked local-model smoke test only when `LAB3_HTR_CHECKPOINT` points to an approved checkpoint. Record model source, checkpoint identity, device, and sample image; do not treat a fake transcriber test as OCR validation.

## Expected result

Every accepted item produces a non-empty editable transcript or a clear item-specific error. A numerical recognition accuracy threshold is not part of this feature's acceptance criteria. The browser remains responsive to each completed response without waiting for the entire batch.