"""Use Azure Read polygons to crop the original page for local OCR."""

import os
from time import monotonic, sleep

import httpx
from PIL import Image
from pydantic import BaseModel, Field, FiniteFloat

from .page_layout import Box, PageLayout, jpeg_preview, line_contrast, orient_page, rectangular_box, separate_line_boxes

API_VERSION = "2024-11-30"
AZURE_MAX_BYTES = 4_000_000
AZURE_MAX_SIDE = 3200
POLL_TIMEOUT = 35.0
Polygon = tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat,
                FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat]


class AzureLayoutError(RuntimeError):
    def __init__(self, status: int, code: str) -> None:
        super().__init__(code)
        self.status = status
        self.code = code


class ReadLine(BaseModel):
    polygon: Polygon


class ReadPage(BaseModel):
    width: FiniteFloat
    height: FiniteFloat
    lines: list[ReadLine] = Field(default_factory=list)


def azure_settings() -> tuple[httpx.URL, str] | None:
    endpoint = os.getenv("AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT", "").strip()
    key = os.getenv("AZURE_DOCUMENT_INTELLIGENCE_KEY", "").strip()
    if not endpoint or not key:
        return None
    try:
        url = httpx.URL(endpoint)
    except httpx.InvalidURL:
        return None
    if url.scheme != "https" or not url.host or url.path != "/" or url.query or url.fragment or url.userinfo:
        return None
    return url, key


def preview_bytes(page: Image.Image) -> bytes:
    preview = jpeg_preview(page, max_bytes=AZURE_MAX_BYTES, max_side=AZURE_MAX_SIDE, min_side=50)
    if preview is None:
        raise AzureLayoutError(422, "azure_image_size")
    return preview[0]


def check_response(response: httpx.Response) -> None:
    if response.status_code == 429:
        raise AzureLayoutError(429, "azure_rate_limited")
    if not response.is_success:
        raise AzureLayoutError(502, "azure_failed")


def read_page(endpoint: httpx.URL, key: str, data: bytes, client: httpx.Client) -> ReadPage:
    response = client.post(
        endpoint.join("/documentintelligence/documentModels/prebuilt-read:analyze"),
        params={"api-version": API_VERSION},
        headers={"Ocp-Apim-Subscription-Key": key, "Content-Type": "image/jpeg"},
        content=data,
        timeout=8.0,
    )
    check_response(response)
    location = endpoint.join(response.headers.get("Operation-Location", ""))
    expected_origin = (endpoint.scheme, endpoint.host, endpoint.port)
    if (
        response.status_code != 202
        or (location.scheme, location.host, location.port) != expected_origin
        or location.userinfo or location.fragment
        or not location.path.startswith("/documentintelligence/documentModels/prebuilt-read/analyzeResults/")
    ):
        raise AzureLayoutError(502, "azure_failed")

    deadline = monotonic() + POLL_TIMEOUT
    while (remaining := deadline - monotonic()) > 1:
        sleep(1)
        response = client.get(location, headers={"Ocp-Apim-Subscription-Key": key}, timeout=min(8, remaining - 1))
        check_response(response)
        result = response.json()
        status = result["status"]
        if status == "succeeded":
            pages = result["analyzeResult"]["pages"]
            if len(pages) != 1:
                raise AzureLayoutError(502, "azure_failed")
            return ReadPage.model_validate(pages[0])
        if status not in {"notStarted", "running"}:
            raise AzureLayoutError(502, "azure_failed")
    raise AzureLayoutError(504, "azure_timeout")


def layout_from_polygons(upright: Image.Image, orientation: int, page: ReadPage) -> PageLayout:
    if page.width <= 0 or page.height <= 0:
        raise AzureLayoutError(502, "azure_failed")
    scale_x, scale_y = upright.width / page.width, upright.height / page.height
    boxes = []
    for line in page.lines:
        xs, ys = line.polygon[::2], line.polygon[1::2]
        box = rectangular_box(
            (min(xs) * scale_x, min(ys) * scale_y, max(xs) * scale_x, max(ys) * scale_y),
            upright.size,
        )
        if box is None:
            raise AzureLayoutError(502, "azure_failed")
        boxes.append(box)
    boxes.sort(key=lambda box: (box.top + box.bottom, box.left))
    if any(upper.bottom > lower.top for upper, lower in zip(boxes, boxes[1:])):
        scale = min(1.0, 1800 / max(upright.size))
        size = (max(1, round(upright.width * scale)), max(1, round(upright.height * scale)))
        sx, sy = size[0] / upright.width, size[1] / upright.height
        preview_boxes = [
            Box(round(left * sx), round(top * sy), round(right * sx), round(bottom * sy))
            for left, top, right, bottom in boxes
        ]
        with upright.resize(size, Image.Resampling.LANCZOS) as preview, line_contrast(preview) as mask:
            separated = separate_line_boxes(mask, preview_boxes)
        boxes = [
            Box(box.left, round(crop.top / sy) if crop.top != old.top else box.top,
                box.right, round(crop.bottom / sy) if crop.bottom != old.bottom else box.bottom)
            for box, old, crop in zip(boxes, preview_boxes, separated, strict=True)
        ]
    return PageLayout(upright, orientation, 0, 0, boxes)


def detect_azure_lines(image: Image.Image) -> PageLayout:
    settings = azure_settings()
    if settings is None:
        raise AzureLayoutError(503, "azure_unavailable")
    upright, orientation = orient_page(image)
    data = preview_bytes(upright)
    try:
        with httpx.Client(follow_redirects=False) as client:
            page = read_page(*settings, data, client)
        return layout_from_polygons(upright, orientation, page)
    except httpx.TimeoutException:
        raise AzureLayoutError(504, "azure_timeout") from None
    except (httpx.HTTPError, httpx.InvalidURL, KeyError, TypeError, ValueError, OverflowError):
        raise AzureLayoutError(502, "azure_failed") from None
