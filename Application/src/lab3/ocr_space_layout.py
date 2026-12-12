"""Turn OCR.space Engine 2 word overlays into full-resolution line crops."""

import os

import httpx
from PIL import Image
from pydantic import BaseModel, Field, FiniteFloat

from .page_layout import (
    Box, PageLayout, align_mask, jpeg_preview, line_contrast, orient_page, rectangular_box, separate_line_boxes,
)

ENDPOINT = "https://api.ocr.space/parse/image"
MAX_PREVIEW_BYTES = 1_000_000
MAX_PREVIEW_SIDE = 1800


class OCRSpaceLayoutError(RuntimeError):
    def __init__(self, status: int, code: str) -> None:
        super().__init__(code)
        self.status = status
        self.code = code


class OverlayWord(BaseModel):
    left: FiniteFloat = Field(alias="Left")
    top: FiniteFloat = Field(alias="Top")
    width: FiniteFloat = Field(alias="Width", gt=0)
    height: FiniteFloat = Field(alias="Height", gt=0)


class OverlayLine(BaseModel):
    words: list[OverlayWord] = Field(alias="Words")


class Overlay(BaseModel):
    lines: list[OverlayLine] = Field(alias="Lines")


def ocr_space_key() -> str:
    return os.getenv("OCR_SPACE_API_KEY", "").strip()


def provider_error(status: int, message: object = None) -> OCRSpaceLayoutError:
    # OCR.space also reports quota, authentication and OCR errors inside HTTP 200.
    detail = str(message).casefold()
    if status == 429 or any(term in detail for term in ("quota", "rate limit", "conversion limit", "request limit", "e500:")):
        return OCRSpaceLayoutError(429, "ocr_space_rate_limited")
    if status in (401, 403) or any(term in detail for term in ("api key is invalid", "invalid api key")):
        return OCRSpaceLayoutError(503, "ocr_space_auth")
    if status in (408, 504) or any(term in detail for term in ("timed out", "timeout")):
        return OCRSpaceLayoutError(504, "ocr_space_timeout")
    if status == 413:
        return OCRSpaceLayoutError(422, "ocr_space_image_size")
    return OCRSpaceLayoutError(502, "ocr_space_failed")


def read_overlay(key: str, data: bytes) -> list[OverlayLine]:
    try:
        with httpx.Client(follow_redirects=False, timeout=httpx.Timeout(45, connect=8)) as client:
            response = client.post(
                ENDPOINT,
                headers={"apikey": key},
                files={"file": ("page.jpg", data, "image/jpeg")},
                data={"OCREngine": "2", "isOverlayRequired": "true", "detectOrientation": "false", "scale": "false"},
            )
        if not response.is_success:
            raise provider_error(response.status_code)

        result = response.json()
        pages = result.get("ParsedResults") or []
        if len(pages) == 1 and str(pages[0].get("FileParseExitCode")) == "-20":
            raise OCRSpaceLayoutError(504, "ocr_space_timeout")
        if result.get("IsErroredOnProcessing") or str(result.get("OCRExitCode")) not in {"1", "2"}:
            raise provider_error(200, result.get("ErrorMessage") or result.get("ErrorDetails"))
        if len(pages) != 1:
            raise provider_error(200)
        page = pages[0]
        if str(page["FileParseExitCode"]) != "1":
            raise provider_error(200, page.get("ErrorMessage"))

        overlay = page.get("TextOverlay")
        lines = Overlay.model_validate(overlay).lines if overlay is not None else []
        if not any(line.words for line in lines) and (page.get("ParsedText") or "").strip():
            raise provider_error(200)
        return lines
    except httpx.TimeoutException:
        raise OCRSpaceLayoutError(504, "ocr_space_timeout") from None
    except (httpx.HTTPError, AttributeError, KeyError, TypeError, ValueError):
        raise OCRSpaceLayoutError(502, "ocr_space_failed") from None


def overlay_boxes(key: str, preview: Image.Image, mask: Image.Image) -> list[Box]:
    with preview:
        encoded = jpeg_preview(preview, max_bytes=MAX_PREVIEW_BYTES, max_side=max(preview.size), min_side=32)
    if encoded is None:
        raise OCRSpaceLayoutError(422, "ocr_space_image_size")
    data, (sent_width, sent_height) = encoded
    sx, sy = mask.width / sent_width, mask.height / sent_height
    boxes = []
    for line in read_overlay(key, data):
        if not line.words:
            continue
        box = rectangular_box((
            min(word.left for word in line.words) * sx,
            min(word.top for word in line.words) * sy,
            max(word.left + word.width for word in line.words) * sx,
            max(word.top + word.height for word in line.words) * sy,
        ), mask.size)
        if box is None:
            raise OCRSpaceLayoutError(502, "ocr_space_failed")
        boxes.append(box)
    boxes.sort(key=lambda box: (box.top + box.bottom, box.left))
    return boxes


def detect_ocr_space_lines(image: Image.Image) -> PageLayout:
    key = ocr_space_key()
    if not key:
        raise OCRSpaceLayoutError(503, "ocr_space_unavailable")

    upright, orientation = orient_page(image)
    scale = min(1.0, MAX_PREVIEW_SIDE / max(upright.size))
    size = (max(1, round(upright.width * scale)), max(1, round(upright.height * scale)))
    with upright.resize(size, Image.Resampling.LANCZOS, reducing_gap=2.0) as preview, line_contrast(preview) as contrast:
        if preview.getextrema() == (255, 255):
            return PageLayout(upright, orientation, 0, 0, [])
        aligned, _, slope, offset = align_mask(contrast)
        try:
            aligned_preview = preview.transform(
                aligned.size, Image.Transform.AFFINE, (1, 0, 0, slope, 1, offset),
                resample=Image.Resampling.BICUBIC, fillcolor=255,
            )
            raw = overlay_boxes(key, aligned_preview, aligned)
            separated = separate_line_boxes(aligned, raw)
            aligned_height = aligned.height
        finally:
            if aligned is not contrast:
                aligned.close()

    rx, ry = upright.width / size[0], upright.height / size[1]
    # Preserve the straight separators in the deskewed coordinate system for
    # overlapping lines. A page with separated provider boxes needs no shear.
    deskew = separated != raw and slope != 0
    boxes = []
    for (left, top, right, bottom), original in zip(separated, raw, strict=True):
        left_shift, right_shift = (0, 0) if deskew else (slope * left + offset, slope * right + offset)
        scaled_top = (top + min(left_shift, right_shift)) * ry
        scaled_bottom = (bottom + max(left_shift, right_shift)) * ry
        box = rectangular_box(
            (left * rx, round(scaled_top) if top != original.top else scaled_top,
             right * rx, round(scaled_bottom) if bottom != original.bottom else scaled_bottom),
            (upright.width, round(aligned_height * ry) if deskew else upright.height),
        )
        if box is None:
            raise OCRSpaceLayoutError(502, "ocr_space_failed")
        boxes.append(box)
    return PageLayout(upright, orientation, slope * ry / rx if deskew else 0, offset * ry if deskew else 0, boxes)
