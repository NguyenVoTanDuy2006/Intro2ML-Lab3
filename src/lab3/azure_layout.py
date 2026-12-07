"""Use Azure Read polygons to crop the original page for local OCR."""

import math
import os
from io import BytesIO
from statistics import median
from time import monotonic, sleep

import httpx
from PIL import Image
from pydantic import BaseModel, Field, FiniteFloat

from .page_layout import Box, PageLayout, orient_page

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
    width, height = page.size
    scale = min(1.0, AZURE_MAX_SIDE / max(page.size))
    while True:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        if min(size) < 50:
            raise AzureLayoutError(422, "azure_image_size")
        with page.resize(size, Image.Resampling.LANCZOS, reducing_gap=2.0) as preview, BytesIO() as output:
            preview.save(output, "JPEG", quality=90)
            if output.tell() < AZURE_MAX_BYTES:
                return output.getvalue()
        scale *= 0.75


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
    polygons = [
        [
            (min(upright.width, max(0, x * scale_x)), min(upright.height, max(0, y * scale_y)))
            for x, y in zip(line.polygon[::2], line.polygon[1::2], strict=True)
        ]
        for line in page.lines
    ]
    slopes = [
        (right[1] - left[1]) / (right[0] - left[0])
        for points in polygons
        for left, right in ((points[0], points[1]), (points[3], points[2]))
        if right[0] - left[0] > 1
    ]
    max_slope = math.tan(math.radians(12))
    slope = median(slopes) if slopes else 0.0
    if not -max_slope <= slope <= max_slope:
        slope = 0.0

    bodies = []
    for points in polygons:
        xs = [x for x, _ in points]
        ys = [y - slope * x for x, y in points]
        left, right = min(xs), max(xs)
        top, bottom = min(ys), max(ys)
        if right <= left or bottom <= top:
            raise AzureLayoutError(502, "azure_failed")
        bodies.append((left, top, right, bottom))
    bodies.sort(key=lambda box: ((box[1] + box[3]) / 2, box[0]))

    boxes = []
    for index, (left, top, right, bottom) in enumerate(bodies):
        padding = max(3, math.ceil((bottom - top) * 0.3))
        padded_top, padded_bottom = top - padding, bottom + padding
        if index and bodies[index - 1][3] <= top:
            padded_top = max(padded_top, (bodies[index - 1][3] + top) / 2)
        if index + 1 < len(bodies) and bottom <= bodies[index + 1][1]:
            padded_bottom = min(padded_bottom, (bottom + bodies[index + 1][1]) / 2)
        if not slope:
            padded_top, padded_bottom = max(0, padded_top), min(upright.height, padded_bottom)
        boxes.append(Box(
            max(0, math.floor(left - padding)), math.floor(padded_top),
            min(upright.width, math.ceil(right + padding)), math.ceil(padded_bottom),
        ))
    return PageLayout(upright, orientation, slope, 0, boxes)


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
