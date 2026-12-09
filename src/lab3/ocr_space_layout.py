"""Turn OCR.space Engine 3 word overlays into full-resolution line crops."""

import math
import os
import re
from statistics import median

import httpx
from PIL import Image
from pydantic import BaseModel, Field, FiniteFloat

from .line_seams import Bounds, contrast_mask, split_overlapping_lines
from .page_layout import PageLayout, align_mask, ink_mask, jpeg_preview, orient_page, pad_line_boxes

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
    text: str | None = Field(default=None, alias="WordText")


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
                data={"OCREngine": "3", "isOverlayRequired": "true", "detectOrientation": "false", "scale": "false"},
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


def extend_line_ink(
    mask: Image.Image, left: float, top: float, right: float, bottom: float,
) -> tuple[float, float]:
    height = bottom - top
    window = math.ceil(height * 2.5)
    max_gap = max(3, round(height * 0.5))
    x0, x1 = max(0, math.floor(left) - window), min(mask.width, math.ceil(right) + window)
    with mask.crop((x0, math.floor(top), x1, math.ceil(bottom))) as band:
        columns, _ = band.getprojection()

    def nearby_ink(edge: int, boundary: int, direction: int) -> int:
        nearest = edge - direction
        for x in range(edge, boundary, direction):
            if abs(x - nearest) > max_gap:
                break
            if columns[x - x0]:
                nearest = x
        return nearest

    # The overlay can end in the middle of a word when the provider only recognizes a prefix.
    start = math.floor(left) - 1
    end = math.ceil(right)
    return min(left, nearby_ink(start, x0 - 1, -1)), max(right, nearby_ink(end, x1, 1) + 1)


def overlay_bounds(
    lines: list[OverlayLine], mask: Image.Image, sx: float, sy: float,
) -> tuple[list[Bounds], list[Bounds]]:
    bodies = []
    watermarks = []
    for line in lines:
        if not line.words:
            continue
        left = max(0, min(word.left for word in line.words) * sx)
        right = min(mask.width, max(word.left + word.width for word in line.words) * sx)
        top = max(0, min(word.top for word in line.words) * sy)
        bottom = min(mask.height, max(word.top + word.height for word in line.words) * sy)
        if left >= right or top >= bottom:
            raise OCRSpaceLayoutError(502, "ocr_space_failed")
        box = (left, top, right, bottom)
        text = " ".join(word.text or "" for word in line.words)
        if (left < mask.width * 0.15 and top > mask.height * 0.85 and right < mask.width * 0.45
                and re.match(r"\s*(?:[a-z]\s+)?shot\s+on\s+\w+", text, re.IGNORECASE)):
            watermarks.append(box)
        else:
            bodies.append(box)
    return bodies, watermarks


def remove_duplicate_boxes(bodies: list[Bounds]) -> list[Bounds]:
    ordered = sorted(bodies, key=lambda box: (box[1] + box[3]) / 2)
    if len(ordered) < 3:
        return ordered
    pitch = median((b[1] + b[3] - a[1] - a[3]) / 2 for a, b in zip(ordered, ordered[1:]))
    distinct: list[Bounds] = []
    for box in ordered:
        if distinct:
            left, top, right, bottom = box
            pl, pt, pr, pb = distinct[-1]
            overlap_x = min(right, pr) - max(left, pl)
            overlap_y = min(bottom, pb) - max(top, pt)
            if (abs(top + bottom - pt - pb) < pitch * 0.9
                    and overlap_x >= 0.8 * max(right - left, pr - pl)
                    and overlap_y >= 0.85 * min(bottom - top, pb - pt)):
                # The tighter box places the center closer to the shared line's ink.
                if (right - left) * (bottom - top) < (pr - pl) * (pb - pt):
                    distinct[-1] = box
                continue
        distinct.append(box)
    return distinct


def detect_ocr_space_lines(image: Image.Image) -> PageLayout:
    key = ocr_space_key()
    if not key:
        raise OCRSpaceLayoutError(503, "ocr_space_unavailable")

    upright, orientation = orient_page(image)
    scale = min(1.0, MAX_PREVIEW_SIDE / max(upright.size))
    size = (max(1, round(upright.width * scale)), max(1, round(upright.height * scale)))
    with upright.resize(size, Image.Resampling.LANCZOS, reducing_gap=2.0) as preview:
        mask = ink_mask(preview)
        if preview.getextrema() == (255, 255):
            return PageLayout(upright, orientation, 0, 0, [])
        contrast = contrast_mask(preview)
        aligned_contrast, _, slope, offset = align_mask(contrast)
        transform = (1, 0, 0, slope, 1, offset)
        aligned_mask = mask.transform(aligned_contrast.size, Image.Transform.AFFINE, transform) if slope else mask
        with preview.transform(
            aligned_mask.size, Image.Transform.AFFINE, transform,
            resample=Image.Resampling.BICUBIC, fillcolor=255,
        ) as aligned:
            encoded = jpeg_preview(aligned, max_bytes=MAX_PREVIEW_BYTES, max_side=max(aligned.size), min_side=32)
    if encoded is None:
        raise OCRSpaceLayoutError(422, "ocr_space_image_size")

    data, (sent_width, sent_height) = encoded
    resize_x, resize_y = upright.width / size[0], upright.height / size[1]
    aligned_height = aligned_mask.height * resize_y
    scale_x, scale_y = aligned_mask.width / sent_width, aligned_mask.height / sent_height
    bodies, watermarks = overlay_bounds(read_overlay(key, data), aligned_mask, scale_x, scale_y)
    raw = remove_duplicate_boxes(bodies)
    dense = split_overlapping_lines(aligned_contrast, raw, resize_x, resize_y, watermarks)
    if dense is None:
        bodies = []
        for left, top, right, bottom in raw:
            left, right = extend_line_ink(aligned_mask, left, top, right, bottom)
            bodies.append((left, top, right, bottom))
        scaled = [(left * resize_x, top * resize_y, right * resize_x, bottom * resize_y)
                  for left, top, right, bottom in bodies]
        boxes, bands = pad_line_boxes(scaled, upright.width, (0, math.ceil(aligned_height))), None
    else:
        boxes, bands = dense
    return PageLayout(upright, orientation, slope * resize_y / resize_x, offset * resize_y, boxes, bands)
