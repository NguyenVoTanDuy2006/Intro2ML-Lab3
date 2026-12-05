"""Load only local OCR weights, on the first request that needs them."""

import os
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from PIL import Image

if TYPE_CHECKING:
    from .ocr_model import NotebookOCR


class ModelUnavailable(RuntimeError):
    pass


@lru_cache(maxsize=1)
def load_model(checkpoint: Path) -> "NotebookOCR":
    try:
        from .ocr_model import NotebookOCR

        return NotebookOCR(checkpoint)
    except Exception as exc:
        raise ModelUnavailable("Cannot load the local OCR checkpoint") from exc


def transcribe_image(image: Image.Image) -> str:
    configured = os.getenv("LAB3_HTR_CHECKPOINT")
    if not configured or not (checkpoint := Path(configured).expanduser()).is_file():
        raise ModelUnavailable("Set LAB3_HTR_CHECKPOINT to a local OCR checkpoint")
    return load_model(checkpoint)(image)
