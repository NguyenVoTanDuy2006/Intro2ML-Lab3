"""Same-origin web app for transient English handwriting transcription."""

import asyncio
from collections.abc import AsyncIterator, Callable
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Request
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel
from python_multipart.exceptions import MultipartParseError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse
from starlette.staticfiles import StaticFiles

from .azure_layout import AzureLayoutError, azure_settings, detect_azure_lines
from .page_layout import Box, detect_lines
from .transcriber import ModelUnavailable, checkpoint_catalog, get_transcriber, transcribe_image

MAX_IMAGE_BYTES = 25_000_000
MAX_REQUEST_BYTES = MAX_IMAGE_BYTES + 64 * 1024
FRONTEND = Path(__file__).resolve().parents[2] / "frontend" / "dist"

Transcriber = Callable[[Image.Image], str]
UploadHandler = Callable[[bytes, str | None], JSONResponse]
PageSegmenter = Literal["local", "azure"]
AZURE_ERRORS = {
    "azure_unavailable": "Chưa cấu hình bộ tách dòng Azure.",
    "azure_image_size": "Kích thước ảnh không phù hợp để tách dòng bằng Azure.",
    "azure_rate_limited": "Azure đang giới hạn số lượt gọi. Hãy thử lại sau hoặc chọn tách dòng cục bộ.",
    "azure_timeout": "Azure chưa trả kết quả. Hãy thử lại hoặc chọn tách dòng cục bộ.",
    "azure_failed": "Azure không tách được dòng. Hãy thử lại hoặc chọn tách dòng cục bộ.",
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


class PageLine(BaseModel):
    number: int
    box: Box
    transcript: str | None = None
    error: Literal["empty_transcript", "inference_failed"] | None = None


class PageTranscription(BaseModel):
    lines: list[PageLine]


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


def recognize_page(
    data: bytes, model: str | None, transcriber: Transcriber | None, segmenter: PageSegmenter,
) -> JSONResponse:
    grayscale = decode_image(data, page=True)
    if isinstance(grayscale, JSONResponse):
        return grayscale
    with grayscale:
        try:
            layout = detect_azure_lines(grayscale) if segmenter == "azure" else detect_lines(grayscale)
        except AzureLayoutError as exc:
            return error(exc.status, exc.code, AZURE_ERRORS[exc.code])
        except (OSError, ValueError, SyntaxError):
            return error(422, "invalid_image", "Không đọc được ảnh.")
        if not layout.lines:
            return error(422, "no_lines", "Không tìm thấy dòng chữ. Hãy kiểm tra độ rõ và bố cục một cột của ảnh.")
        try:
            if transcriber is not None:
                selected = transcriber
            else:
                selected = get_transcriber(model if model is not None else checkpoint_catalog()[1])
        except ModelUnavailable:
            return error(503, "model_unavailable", "Mô hình nhận dạng cục bộ chưa sẵn sàng.")

        lines = []
        for number, box in enumerate(layout.lines, start=1):
            source = layout.source_box(box)
            try:
                with layout.crop(box) as crop:
                    transcript = " ".join(selected(crop).strip().splitlines())
            except Exception:
                lines.append(PageLine(number=number, box=source, error="inference_failed"))
                continue
            if transcript:
                lines.append(PageLine(number=number, box=source, transcript=transcript))
            else:
                lines.append(PageLine(number=number, box=source, error="empty_transcript"))
    page = PageTranscription(lines=lines)
    return JSONResponse(page.model_dump(mode="json", exclude_none=True), headers={"Cache-Control": "no-store"})


def create_app(transcriber: Transcriber | None = None) -> FastAPI:
    app = FastAPI(title="Lab 3 English Handwriting")
    inference_slot = asyncio.Lock()

    @app.get("/api/models")
    def list_models() -> ModelCatalog:
        models, default_model = checkpoint_catalog()
        return ModelCatalog(models=list(models), default_model=default_model)

    @app.get("/api/page-segmenters")
    def list_page_segmenters() -> list[PageSegmenter]:
        return ["local", "azure"] if azure_settings() is not None else ["local"]

    async def process_upload(request: Request, model: str | None, handler: UploadHandler) -> JSONResponse:
        media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        if media_type != "multipart/form-data":
            return error(415, "unsupported_format", "Hãy gửi một ảnh JPG hoặc PNG.")
        length = request.headers.get("content-length", "")
        if length.isdecimal() and int(length) > MAX_REQUEST_BYTES:
            return too_large()

        async with inference_slot:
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
                if len(data) > MAX_IMAGE_BYTES:
                    return too_large()
                return await run_in_threadpool(handler, data, model)
            finally:
                await form.close()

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
        request: Request, model: str | None = None, segmenter: PageSegmenter = "local",
    ) -> JSONResponse:
        return await process_upload(
            request, model, partial(recognize_page, transcriber=transcriber, segmenter=segmenter),
        )

    @app.get("/", include_in_schema=False, response_model=None)
    async def index() -> FileResponse | PlainTextResponse:
        page = FRONTEND / "index.html"
        if not page.is_file():
            return PlainTextResponse("Chưa build giao diện. Chạy npm ci và npm run build trong frontend.", 503)
        return FileResponse(page, headers={"Cache-Control": "no-store"})

    app.mount("/assets", StaticFiles(directory=FRONTEND / "assets", check_dir=False), name="assets")
    return app


app = create_app()
