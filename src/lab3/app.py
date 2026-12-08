"""Same-origin web app for transient English handwriting transcription."""

import asyncio
from base64 import b64encode
from collections.abc import AsyncIterator, Callable
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import Literal, NamedTuple
from uuid import uuid4

from fastapi import FastAPI, Request
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel
from python_multipart.exceptions import MultipartParseError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from starlette.staticfiles import StaticFiles

from .azure_layout import AzureLayoutError, azure_settings, detect_azure_lines
from .ocr_space_layout import OCRSpaceLayoutError, detect_ocr_space_lines, ocr_space_key
from .page_layout import Box, PageLayout, jpeg_preview
from .transcriber import ModelUnavailable, checkpoint_catalog, get_transcriber, transcribe_image

MAX_IMAGE_BYTES = 25_000_000
MAX_REQUEST_BYTES = MAX_IMAGE_BYTES + 64 * 1024
SEGMENTATION_TTL = 30 * 60
MAX_SEGMENTATION_CACHE_BYTES = 256 * 1024 * 1024
MAX_CACHED_SEGMENTATIONS = 16
FRONTEND = Path(__file__).resolve().parents[2] / "frontend" / "dist"

Transcriber = Callable[[Image.Image], str]
UploadHandler = Callable[[bytes, str | None], JSONResponse]
PageSegmenter = Literal["azure", "ocr-space"]
PAGE_SEGMENTERS: dict[PageSegmenter, Callable[[Image.Image], PageLayout]] = {
    "azure": detect_azure_lines,
    "ocr-space": detect_ocr_space_lines,
}
SEGMENTER_ERRORS = {
    "azure_unavailable": "Chưa cấu hình bộ tách dòng Azure.",
    "azure_image_size": "Kích thước ảnh không phù hợp để tách dòng bằng Azure.",
    "azure_rate_limited": "Azure đang giới hạn số lượt gọi. Hãy thử lại sau hoặc đổi bộ tách dòng.",
    "azure_timeout": "Azure chưa trả kết quả. Hãy thử lại hoặc đổi bộ tách dòng.",
    "azure_failed": "Azure không tách được dòng. Hãy thử lại hoặc đổi bộ tách dòng.",
    "ocr_space_unavailable": "Chưa cấu hình bộ tách dòng OCR.space.",
    "ocr_space_auth": "OCR.space từ chối khóa API. Hãy kiểm tra cấu hình.",
    "ocr_space_image_size": "Kích thước ảnh không phù hợp để tách dòng bằng OCR.space.",
    "ocr_space_rate_limited": "OCR.space đang giới hạn số lượt gọi. Hãy thử lại sau hoặc đổi bộ tách dòng.",
    "ocr_space_timeout": "OCR.space chưa trả kết quả. Hãy thử lại hoặc đổi bộ tách dòng.",
    "ocr_space_failed": "OCR.space không tách được dòng. Hãy thử lại hoặc đổi bộ tách dòng.",
}
IMAGE_UPLOAD = {
    "requestBody": {
        "required": True,
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "required": ["file"],
                    "properties": {"file": {"type": "string", "format": "binary"}},
                }
            }
        },
    }
}


class Transcription(BaseModel):
    transcript: str


class TranscriptionError(BaseModel):
    code: str
    message: str


class SegmentedLine(BaseModel):
    number: int
    box: Box
    crop_preview: str | None = None


class PageLine(SegmentedLine):
    transcript: str | None = None
    error: Literal["empty_transcript", "inference_failed"] | None = None


class PageTranscription(BaseModel):
    lines: list[PageLine]


class PageSegmentation(BaseModel):
    id: str
    lines: list[SegmentedLine]


class LineCrop(NamedTuple):
    box: Box
    image: Image.Image


class CachedSegmentation(NamedTuple):
    crops: list[LineCrop]
    expiry: asyncio.TimerHandle
    pixels: int


class ModelCatalog(BaseModel):
    models: list[str]
    default_model: str | None


class UploadTooLarge(MultiPartException):
    pass


class InMemoryUploadParser(MultiPartParser):
    spool_max_size = MAX_REQUEST_BYTES


async def limited_body(request: Request) -> AsyncIterator[bytes]:
    received = 0
    async for chunk in request.stream():
        received += len(chunk)
        if received > MAX_REQUEST_BYTES:
            raise UploadTooLarge("Request exceeded the upload limit")
        yield chunk


def error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse(
        {"code": code, "message": message},
        status_code=status,
        headers={"Cache-Control": "no-store"},
    )


def too_large() -> JSONResponse:
    return error(413, "image_too_large", "Ảnh hoặc yêu cầu tải lên vượt quá giới hạn 25 MB.")


def decode_image(data: bytes, *, page: bool = False) -> Image.Image | JSONResponse:
    try:
        with Image.open(BytesIO(data)) as image:
            if image.format not in {"JPEG", "PNG"}:
                return error(415, "unsupported_format", "Chỉ hỗ trợ ảnh JPG hoặc PNG.")
            image.load()
            if page and ("A" in image.getbands() or "transparency" in image.info):
                with image.convert("RGBA") as rgba, Image.new("RGB", image.size, "white") as paper:
                    paper.paste(rgba, mask=rgba.getchannel("A"))
                    grayscale = paper.convert("L")
                    grayscale.info["exif"] = image.getexif().tobytes()
                    return grayscale
            return image.convert("L")
    except UnidentifiedImageError:
        if not data or data.startswith((b"\xff\xd8", b"\x89PNG\r\n\x1a\n")):
            return error(422, "invalid_image", "Không đọc được ảnh.")
        return error(415, "unsupported_format", "Chỉ hỗ trợ ảnh JPG hoặc PNG.")
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return error(422, "invalid_image", "Không đọc được ảnh.")


def recognize(data: bytes, transcriber: Transcriber) -> JSONResponse:
    grayscale = decode_image(data)
    if isinstance(grayscale, JSONResponse):
        return grayscale
    try:
        with grayscale:
            transcript = " ".join(transcriber(grayscale).strip().splitlines())
    except ModelUnavailable:
        return error(503, "model_unavailable", "Mô hình nhận dạng cục bộ chưa sẵn sàng.")
    except Exception:
        return error(500, "inference_failed", "Nhận dạng thất bại. Hãy thử lại ảnh này.")

    if not transcript:
        return error(422, "empty_transcript", "Không nhận dạng được chữ nào trong ảnh.")
    return JSONResponse({"transcript": transcript}, headers={"Cache-Control": "no-store"})


def crop_preview(image: Image.Image) -> str | None:
    try:
        preview = jpeg_preview(image, max_bytes=64_000, max_side=1200, min_side=1)
    except OSError:
        return None
    if preview is None:
        return None
    return "data:image/jpeg;base64," + b64encode(preview[0]).decode("ascii")


def segment_page(data: bytes, segmenter: PageSegmenter) -> PageLayout | JSONResponse:
    grayscale = decode_image(data, page=True)
    if isinstance(grayscale, JSONResponse):
        return grayscale
    layout = None
    try:
        layout = PAGE_SEGMENTERS[segmenter](grayscale)
        if layout.lines:
            return layout
        layout.image.close()
        return error(422, "no_lines", "Không tìm thấy dòng chữ. Hãy kiểm tra độ rõ và bố cục một cột của ảnh.")
    except (AzureLayoutError, OCRSpaceLayoutError) as exc:
        return error(exc.status, exc.code, SEGMENTER_ERRORS[exc.code])
    except (OSError, ValueError, SyntaxError):
        return error(422, "invalid_image", "Không đọc được ảnh.")
    finally:
        if layout is None or layout.image is not grayscale:
            grayscale.close()


def json_result(result: BaseModel) -> JSONResponse:
    return JSONResponse(result.model_dump(mode="json", exclude_none=True), headers={"Cache-Control": "no-store"})


def select_page_model(model: str | None, transcriber: Transcriber | None) -> Transcriber | JSONResponse:
    try:
        return transcriber if transcriber is not None else get_transcriber(
            model if model is not None else checkpoint_catalog()[1],
        )
    except ModelUnavailable:
        return error(503, "model_unavailable", "Mô hình nhận dạng cục bộ chưa sẵn sàng.")


def recognize_crop(line: PageLine, crop: Image.Image, selected: Transcriber) -> PageLine:
    try:
        transcript = " ".join(selected(crop).strip().splitlines())
    except Exception:
        line.error = "inference_failed"
    else:
        if transcript:
            line.transcript = transcript
        else:
            line.error = "empty_transcript"
    return line


def recognize_layout(
    layout: PageLayout, model: str | None, transcriber: Transcriber | None, include_crops: bool = False,
) -> JSONResponse:
    selected = select_page_model(model, transcriber)
    if isinstance(selected, JSONResponse):
        return selected
    lines = []
    for number, box in enumerate(layout.lines, start=1):
        line = PageLine(number=number, box=layout.source_box(box))
        try:
            with layout.crop(box) as crop:
                if include_crops:
                    line.crop_preview = crop_preview(crop)
                recognize_crop(line, crop, selected)
        except Exception:
            line.error = "inference_failed"
        lines.append(line)
    return json_result(PageTranscription(lines=lines))


def recognize_page(
    data: bytes, model: str | None, transcriber: Transcriber | None, segmenter: PageSegmenter,
    include_crops: bool = False,
) -> JSONResponse:
    layout = segment_page(data, segmenter)
    if isinstance(layout, JSONResponse):
        return layout
    with layout.image:
        return recognize_layout(layout, model, transcriber, include_crops)


def prepare_segmentation(
    data: bytes, segmenter: PageSegmenter,
) -> tuple[list[LineCrop], list[SegmentedLine], int] | JSONResponse:
    layout = segment_page(data, segmenter)
    if isinstance(layout, JSONResponse):
        return layout
    with layout.image:
        pixels = sum((box.right - box.left) * (box.bottom - box.top) for box in layout.lines)
        if pixels > MAX_SEGMENTATION_CACHE_BYTES:
            return error(413, "segmentation_too_large", "Các vùng cắt quá lớn. Hãy dùng ảnh trang nhỏ hơn.")
        crops, lines = [], []
        for number, box in enumerate(layout.lines, start=1):
            crop = layout.crop(box)
            source = layout.source_box(box)
            crops.append(LineCrop(source, crop))
            lines.append(SegmentedLine(number=number, box=source, crop_preview=crop_preview(crop)))
    return crops, lines, pixels


def recognize_cached_crops(crops: list[LineCrop], model: str | None, transcriber: Transcriber | None) -> JSONResponse:
    selected = select_page_model(model, transcriber)
    if isinstance(selected, JSONResponse):
        return selected
    lines = [
        recognize_crop(PageLine(number=number, box=box), image, selected)
        for number, (box, image) in enumerate(crops, start=1)
    ]
    return json_result(PageTranscription(lines=lines))


def create_app(transcriber: Transcriber | None = None) -> FastAPI:
    app = FastAPI(title="Lab 3 English Handwriting")
    inference_slot = asyncio.Lock()
    segmentations: dict[str, CachedSegmentation] = {}
    cached_pixels = 0

    def release_segmentation(id: str) -> None:
        nonlocal cached_pixels
        cached = segmentations.pop(id, None)
        if cached is not None:
            cached.expiry.cancel()
            cached_pixels -= cached.pixels

    def cache_segmentation(crops: list[LineCrop], pixels: int) -> str:
        nonlocal cached_pixels
        while segmentations and (
            cached_pixels + pixels > MAX_SEGMENTATION_CACHE_BYTES or len(segmentations) >= MAX_CACHED_SEGMENTATIONS
        ):
            release_segmentation(next(iter(segmentations)))
        id = uuid4().hex
        expiry = asyncio.get_running_loop().call_later(SEGMENTATION_TTL, release_segmentation, id)
        segmentations[id] = CachedSegmentation(crops, expiry, pixels)
        cached_pixels += pixels
        return id

    @app.get("/api/models")
    def list_models() -> ModelCatalog:
        models, default_model = checkpoint_catalog()
        return ModelCatalog(models=list(models), default_model=default_model)

    @app.get("/api/page-segmenters")
    def list_page_segmenters() -> list[PageSegmenter]:
        segmenters: list[PageSegmenter] = []
        if ocr_space_key():
            segmenters.append("ocr-space")
        if azure_settings() is not None:
            segmenters.append("azure")
        return segmenters

    async def read_upload(request: Request) -> bytes | JSONResponse:
        media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if media_type != "multipart/form-data":
            return error(415, "unsupported_format", "Hãy gửi một ảnh JPG hoặc PNG.")
        length = request.headers.get("content-length", "")
        if length.isdecimal() and int(length) > MAX_REQUEST_BYTES:
            return too_large()

        parser = InMemoryUploadParser(request.headers, limited_body(request), max_files=1, max_fields=0)
        try:
            form = await parser.parse()
        except UploadTooLarge:
            return too_large()
        except (MultiPartException, MultipartParseError):
            return error(422, "invalid_image", "Yêu cầu phải chứa một tệp ảnh.")
        try:
            upload = form.get("file")
            if not isinstance(upload, UploadFile):
                return error(422, "invalid_image", "Yêu cầu phải chứa một tệp ảnh.")
            if upload.size is not None and upload.size > MAX_IMAGE_BYTES:
                return too_large()
            data = await upload.read(MAX_IMAGE_BYTES + 1)
            return too_large() if len(data) > MAX_IMAGE_BYTES else data
        finally:
            await form.close()

    async def process_upload(request: Request, model: str | None, handler: UploadHandler) -> JSONResponse:
        async with inference_slot:
            data = await read_upload(request)
            if isinstance(data, JSONResponse):
                return data
            return await run_in_threadpool(handler, data, model)

    def recognize_line(data: bytes, model: str | None) -> JSONResponse:
        selected = transcriber if transcriber is not None else partial(transcribe_image, model_id=model)
        return recognize(data, selected)

    @app.post(
        "/api/transcriptions",
        response_model=Transcription,
        responses={status: {"model": TranscriptionError} for status in (413, 415, 422, 503, 500)},
        openapi_extra=IMAGE_UPLOAD,
    )
    async def transcribe(request: Request, model: str | None = None) -> JSONResponse:
        return await process_upload(request, model, recognize_line)

    @app.post(
        "/api/page-transcriptions",
        response_model=PageTranscription,
        responses={status: {"model": TranscriptionError} for status in (413, 415, 422, 429, 502, 503, 504)},
        openapi_extra=IMAGE_UPLOAD,
    )
    async def transcribe_page(
        request: Request, segmenter: PageSegmenter, model: str | None = None,
        include_crops: bool = False,
    ) -> JSONResponse:
        return await process_upload(
            request, model, partial(
                recognize_page, transcriber=transcriber, segmenter=segmenter, include_crops=include_crops,
            ),
        )

    @app.post(
        "/api/page-segmentations",
        response_model=PageSegmentation,
        responses={status: {"model": TranscriptionError} for status in (413, 415, 422, 429, 502, 503, 504)},
        openapi_extra=IMAGE_UPLOAD,
    )
    async def create_segmentation(request: Request, segmenter: PageSegmenter) -> JSONResponse:
        async with inference_slot:
            data = await read_upload(request)
            if isinstance(data, JSONResponse):
                return data
            result = await run_in_threadpool(prepare_segmentation, data, segmenter)
            if isinstance(result, JSONResponse):
                return result
            crops, lines, pixels = result
            return json_result(PageSegmentation(id=cache_segmentation(crops, pixels), lines=lines))

    @app.post(
        "/api/page-segmentations/{id}/transcriptions",
        response_model=PageTranscription,
        responses={status: {"model": TranscriptionError} for status in (410, 503)},
    )
    async def transcribe_segmentation(id: str, model: str | None = None) -> JSONResponse:
        async with inference_slot:
            cached = segmentations.get(id)
            if cached is None:
                return error(410, "segmentation_expired", "Ảnh cắt đã hết hạn. Hãy tách dòng lại.")
            return await run_in_threadpool(recognize_cached_crops, cached.crops, model, transcriber)

    @app.delete("/api/page-segmentations/{id}", status_code=204)
    async def delete_segmentation(id: str) -> Response:
        release_segmentation(id)
        return Response(status_code=204, headers={"Cache-Control": "no-store"})

    @app.get("/", include_in_schema=False, response_model=None)
    async def index() -> FileResponse | PlainTextResponse:
        page = FRONTEND / "index.html"
        if not page.is_file():
            return PlainTextResponse("Chưa build giao diện. Chạy npm ci và npm run build trong frontend.", 503)
        return FileResponse(page, headers={"Cache-Control": "no-store"})

    app.mount("/assets", StaticFiles(directory=FRONTEND / "assets", check_dir=False), name="assets")
    return app


app = create_app()
