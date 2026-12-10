"""Load only local OCR weights, on the first request that needs them."""

import os
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Callable

from PIL import Image

if TYPE_CHECKING:
    from .ocr_model import NotebookOCR

CHECKPOINTS = Path(__file__).resolve().parents[2] / "checkpoints"
MODEL_FILES = {
    "m1": Path("M1/best.pt"),
    "m2": Path("M2/best.pt"),
    "m3": Path("M3/best.pt"),
    "m4-global": Path("M4/global/best.pt"),
    "m4-local": Path("M4/local/best.pt"),
}


class ModelUnavailable(RuntimeError):
    pass


@lru_cache(maxsize=1)
def load_model(checkpoint: Path) -> "NotebookOCR":
    try:
        from .ocr_model import NotebookOCR

        return NotebookOCR(checkpoint)
    except Exception as exc:
        raise ModelUnavailable("Cannot load the local OCR checkpoint") from exc


def configured_checkpoint() -> Path | None:
    configured = os.getenv("LAB3_HTR_CHECKPOINT")
    if configured and (checkpoint := Path(configured).expanduser()).is_file():
        return checkpoint.resolve()
    return None


def checkpoint_catalog() -> tuple[dict[str, Path], str | None]:
    models = {
        model_id: path.resolve()
        for model_id, relative in MODEL_FILES.items()
        if (path := CHECKPOINTS / relative).is_file()
    }
    configured = configured_checkpoint()
    if configured is not None:
        for model_id, path in models.items():
            if path == configured:
                return models, model_id
        models["configured"] = configured
        return models, "configured"
    return models, "m3" if "m3" in models else next(iter(models), None)


def get_transcriber(model_id: str | None = None) -> Callable[[Image.Image], str]:
    if model_id is None:
        checkpoint = configured_checkpoint()
    else:
        models, _ = checkpoint_catalog()
        checkpoint = models.get(model_id)
    if checkpoint is None:
        raise ModelUnavailable("The requested OCR checkpoint is unavailable")
    return load_model(checkpoint)


def transcribe_image(image: Image.Image, *, model_id: str | None = None) -> str:
    return get_transcriber(model_id)(image)
