"""Same-origin web app for transient English handwriting transcription."""

import asyncio
from base64 import b64encode
from collections.abc import AsyncIterator, Callable
from functools import partial
from io import BytesIO
from pathlib import Path
from typing import Literal, NamedTuple
from uuid import uuid4

import numpy as np
from fastapi import Depends, FastAPI, Query, Request
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel
from python_multipart.exceptions import MultipartParseError
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.responses import FileResponse, JSONResponse, PlainTextResponse, Response
from starlette.staticfiles import StaticFiles

from .azure_layout import AzureLayoutError, azure_settings, detect_azure_lines
from .kraken_layout import KrakenLayoutError, detect_kraken_lines, kraken_command
from .ocr_space_layout import OCRSpaceLayoutError, detect_ocr_space_lines, ocr_space_key
from .page_layout import Box, PageLayout, jpeg_preview
from .projection_layout import detect_projection_lines
from .transcriber import ModelUnavailable, checkpoint_catalog, get_transcriber

MAX_IMAGE_BYTES = 25_000_000
MAX_REQUEST_BYTES = MAX_IMAGE_BYTES + 64 * 1024
SEGMENTATION_TTL = 30 * 60
MAX_SEGMENTATION_CACHE_BYTES = 256 * 1024 * 1024
MAX_CACHED_SEGMENTATIONS = 16
FRONTEND = Path(__file__).resolve().parents[2] / "frontend" / "dist"

Transcriber = Callable[[Image.Image], str]
UploadHandler = Callable[[bytes, str | None], JSONResponse]
PageSegmenter = Literal["azure", "ocr-space", "kraken", "projection"]
InspectionMode = Literal["single", "multiple"]
InspectionPaddingColor = Literal["black", "white"]
PAGE_SEGMENTERS: dict[PageSegmenter, Callable[[Image.Image], PageLayout]] = {
    "azure": detect_azure_lines,
    "ocr-space": detect_ocr_space_lines,
    "kraken": detect_kraken_lines,
    "projection": detect_projection_lines,
}
SEGMENTER_ERRORS = {
    "kraken_unavailable": "Chưa cài hoặc cấu hình bộ tách dòng Kraken.",
    "kraken_timeout": "Kraken chưa tách xong trong thời gian cho phép. Hãy thử ảnh nhỏ hơn.",
    "kraken_failed": "Kraken không tách được dòng. Hãy thử lại hoặc đổi bộ tách dòng.",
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


class InferenceSettings(NamedTuple):
    padding_color: InspectionPaddingColor = "white"
    upscale: bool = False
    contrast: int = 100

    def bind(self, selected: Transcriber) -> Transcriber:
        if self == InferenceSettings():
            return selected
        return partial(selected, padding_color=self.padding_color, upscale=self.upscale, contrast=self.contrast)


def inference_settings(
    padding_color: InspectionPaddingColor = "white",
    upscale: bool = False, contrast: int = Query(100, ge=100, le=300),
) -> InferenceSettings:
    return InferenceSettings(padding_color, upscale, contrast)


class Transcription(BaseModel):
    transcript: str
    preprocessed_preview: str | None = None


class TranscriptionError(BaseModel):
    code: str
    message: str
    preprocessed_preview: str | None = None


class SegmentedLine(BaseModel):
    number: int
    box: Box
    crop_preview: str | None = None


class PageLine(SegmentedLine):
    preprocessed_preview: str | None = None
    transcript: str | None = None
    error: Literal["empty_transcript", "inference_failed"] | None = None


class PageTranscription(BaseModel):
    lines: list[PageLine]


class InspectionLine(BaseModel):
    number: int
    box: Box
    crop_preview: str | None = None
    preprocessed_preview: str | None = None
    padding_color: InspectionPaddingColor = "white"
    padding_tblr: tuple[int, int, int, int] | None = None
    transcript: str | None = None
    error: Literal["empty_transcript", "inference_failed"] | None = None


class ImageInspection(BaseModel):
    lines: list[InspectionLine]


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


def error(status: int, code: str, message: str, *, preview: str | None = None) -> JSONResponse:
    return JSONResponse(
        TranscriptionError(code=code, message=message, preprocessed_preview=preview).model_dump(exclude_none=True),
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


def recognize(
    data: bytes, select_model: Callable[[], Transcriber], settings: InferenceSettings,
) -> JSONResponse:
    grayscale = decode_image(data)
    if isinstance(grayscale, JSONResponse):
        return grayscale
    preview = None

    def save_preview(value: str) -> None:
        nonlocal preview
        preview = value

    try:
        with grayscale:
            transcript = " ".join(
                transcribe_with_preview(grayscale, select_model(), settings, save_preview).strip().splitlines()
            )
    except ModelUnavailable:
        return error(503, "model_unavailable", "Mô hình nhận dạng cục bộ chưa sẵn sàng.")
    except Exception:
        return error(500, "inference_failed", "Nhận dạng thất bại. Hãy thử lại ảnh này.", preview=preview)

    if not transcript:
        return error(422, "empty_transcript", "Không nhận dạng được chữ nào trong ảnh.", preview=preview)
    return json_result(Transcription(transcript=transcript, preprocessed_preview=preview))


def crop_preview(image: Image.Image) -> str | None:
    try:
        preview = jpeg_preview(image, max_bytes=64_000, max_side=1200, min_side=1)
    except OSError:
        return None
    if preview is None:
        return None
    return "data:image/jpeg;base64," + b64encode(preview[0]).decode("ascii")


def preprocessed_preview(pixels: np.ndarray) -> str:
    data = np.rint(np.clip(pixels, 0, 1) * 255).astype(np.uint8)
    with BytesIO() as stream:
        Image.fromarray(data).save(stream, format="PNG", optimize=True)
        encoded = b64encode(stream.getvalue()).decode("ascii")
    return "data:image/png;base64," + encoded


def segment_page(data: bytes, segmenter: PageSegmenter, *, contrast: int = 100) -> PageLayout | JSONResponse:
    grayscale = decode_image(data, page=True)
    if isinstance(grayscale, JSONResponse):
        return grayscale
    layout = None
    try:
        if contrast != 100:
            factor = contrast / 100
            lookup = [max(0, min(255, round((value - 127.5) * factor + 127.5))) for value in range(256)]
            with grayscale:
                adjusted = grayscale.point(lookup)
            grayscale = adjusted
        layout = PAGE_SEGMENTERS[segmenter](grayscale)
        if layout.lines:
            return layout
        layout.image.close()
        return error(422, "no_lines", "Không tìm thấy dòng chữ. Hãy kiểm tra độ rõ và bố cục một cột của ảnh.")
    except (AzureLayoutError, KrakenLayoutError, OCRSpaceLayoutError) as exc:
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


def transcribe_with_preview(
    crop: Image.Image, selected: Transcriber, settings: InferenceSettings,
    save_preview: Callable[[str], None],
) -> str:
    prepare = getattr(selected, "prepare_input_with_metadata", None)
    transcribe_prepared = getattr(selected, "transcribe_prepared", None)
    if callable(prepare) and callable(transcribe_prepared):
        prepared = prepare(crop, padding_color=settings.padding_color, upscale=settings.upscale, contrast=settings.contrast)
        save_preview(preprocessed_preview(prepared.pixels))
        return transcribe_prepared(prepared.pixels)
    return settings.bind(selected)(crop)


def recognize_crop(
    line: PageLine, crop: Image.Image, selected: Transcriber, settings: InferenceSettings,
) -> PageLine:
    def save_preview(value: str) -> None:
        line.preprocessed_preview = value

    try:
        transcript = " ".join(transcribe_with_preview(crop, selected, settings, save_preview).strip().splitlines())
    except Exception:
        line.error = "inference_failed"
    else:
        if transcript:
            line.transcript = transcript
        else:
            line.error = "empty_transcript"
    return line


def inspect_crop(
    number: int, box: Box, crop: Image.Image, selected: Transcriber,
    padding_color: InspectionPaddingColor, *, upscale: bool = False, contrast: int = 100,
) -> InspectionLine:
    line = InspectionLine(
        number=number, box=box, crop_preview=crop_preview(crop), padding_color=padding_color,
    )
    try:
        prepare_with_metadata = getattr(selected, "prepare_input_with_metadata", None)
        transcribe_prepared = getattr(selected, "transcribe_prepared", None)
        if callable(prepare_with_metadata) and callable(transcribe_prepared):
            prepared = prepare_with_metadata(crop, padding_color=padding_color, upscale=upscale, contrast=contrast)
            pixels = prepared.pixels
            line.padding_tblr = prepared.padding_tblr
            line.preprocessed_preview = preprocessed_preview(pixels)
            transcript = transcribe_prepared(pixels)
        else:
            from .ocr_model import preprocess_for_inference_with_metadata

            prepared = preprocess_for_inference_with_metadata(crop, padding_color=padding_color, upscale=upscale, contrast=contrast)
            line.padding_tblr = prepared.padding_tblr
            line.preprocessed_preview = preprocessed_preview(prepared.pixels)
            if padding_color == "black" or upscale or contrast != 100:
                raise RuntimeError("The selected transcriber does not accept prepared model inputs")
            transcript = selected(crop)
    except Exception:
        line.error = "inference_failed"
    else:
        normalized = " ".join(transcript.strip().splitlines())
        if normalized:
            line.transcript = normalized
        else:
            line.error = "empty_transcript"
    return line


def inspect_image(
    data: bytes, model: str | None, mode: InspectionMode, segmenter: PageSegmenter | None,
    transcriber: Transcriber | None, padding_color: InspectionPaddingColor, *,
    upscale: bool = False, contrast: int = 100, preprocess_before_split: bool = False,
) -> JSONResponse:
    selected = select_page_model(model, transcriber)
    if isinstance(selected, JSONResponse):
        return selected
    if mode == "single":
        grayscale = decode_image(data)
        if isinstance(grayscale, JSONResponse):
            return grayscale
        with grayscale:
            box = Box(0, 0, grayscale.width, grayscale.height)
            return json_result(ImageInspection(lines=[
                inspect_crop(1, box, grayscale, selected, padding_color, upscale=upscale, contrast=contrast),
            ]))
    if segmenter is None:
        return error(503, "segmenter_unavailable", "Hãy chọn bộ tách dòng.")
    layout = segment_page(data, segmenter, contrast=contrast if preprocess_before_split else 100)
    if isinstance(layout, JSONResponse):
        return layout
    with layout.image:
        lines = []
        for number, box in enumerate(layout.lines, start=1):
            try:
                with layout.crop_line(number - 1) as crop:
                    lines.append(inspect_crop(
                        number, layout.source_box(box), crop, selected, padding_color, upscale=upscale,
                        contrast=100 if preprocess_before_split else contrast,
                    ))
            except Exception:
                lines.append(InspectionLine(
                    number=number, box=layout.source_box(box), padding_color=padding_color,
                    error="inference_failed",
                ))
        return json_result(ImageInspection(lines=lines))


def recognize_layout(
    layout: PageLayout, model: str | None, transcriber: Transcriber | None, include_crops: bool = False,
    settings: InferenceSettings = InferenceSettings(),
) -> JSONResponse:
    selected = select_page_model(model, transcriber)
    if isinstance(selected, JSONResponse):
        return selected
    lines = []
    for number, box in enumerate(layout.lines, start=1):
        line = PageLine(number=number, box=layout.source_box(box))
        try:
            with layout.crop_line(number - 1) as crop:
                if include_crops:
                    line.crop_preview = crop_preview(crop)
                recognize_crop(line, crop, selected, settings)
        except Exception:
            line.error = "inference_failed"
        lines.append(line)
    return json_result(PageTranscription(lines=lines))


def recognize_page(
    data: bytes, model: str | None, transcriber: Transcriber | None, segmenter: PageSegmenter,
    include_crops: bool = False, settings: InferenceSettings = InferenceSettings(),
) -> JSONResponse:
    layout = segment_page(data, segmenter)
    if isinstance(layout, JSONResponse):
        return layout
    with layout.image:
        return recognize_layout(layout, model, transcriber, include_crops, settings)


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
            crop = layout.crop_line(number - 1)
            source = layout.source_box(box)
            crops.append(LineCrop(source, crop))
            lines.append(SegmentedLine(number=number, box=source, crop_preview=crop_preview(crop)))
    return crops, lines, pixels


def recognize_cached_crops(
    crops: list[LineCrop], model: str | None, transcriber: Transcriber | None,
    settings: InferenceSettings = InferenceSettings(),
) -> JSONResponse:
    selected = select_page_model(model, transcriber)
    if isinstance(selected, JSONResponse):
        return selected
    lines = [
        recognize_crop(PageLine(number=number, box=box), image, selected, settings)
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
        if kraken_command() is not None:
            segmenters.append("kraken")
        segmenters.append("projection")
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

    def recognize_line(data: bytes, model: str | None, *, settings: InferenceSettings) -> JSONResponse:
        def select_model() -> Transcriber:
            return transcriber if transcriber is not None else get_transcriber(model)

        return recognize(data, select_model, settings)

    @app.post(
        "/api/transcriptions",
        response_model=Transcription,
        responses={status: {"model": TranscriptionError} for status in (413, 415, 422, 503, 500)},
        openapi_extra=IMAGE_UPLOAD,
    )
    async def transcribe(
        request: Request, model: str | None = None, settings: InferenceSettings = Depends(inference_settings),
    ) -> JSONResponse:
        return await process_upload(request, model, partial(recognize_line, settings=settings))

    @app.post(
        "/api/page-transcriptions",
        response_model=PageTranscription,
        responses={status: {"model": TranscriptionError} for status in (413, 415, 422, 429, 502, 503, 504)},
        openapi_extra=IMAGE_UPLOAD,
    )
    async def transcribe_page(
        request: Request, segmenter: PageSegmenter, model: str | None = None,
        include_crops: bool = False, settings: InferenceSettings = Depends(inference_settings),
    ) -> JSONResponse:
        return await process_upload(
            request, model, partial(
                recognize_page, transcriber=transcriber, segmenter=segmenter, include_crops=include_crops, settings=settings,
            ),
        )

    @app.post(
        "/api/inspections",
        response_model=ImageInspection,
        responses={status: {"model": TranscriptionError} for status in (413, 415, 422, 429, 500, 502, 503, 504)},
        openapi_extra=IMAGE_UPLOAD,
    )
    async def inspect_uploaded_image(
        request: Request, mode: InspectionMode = "multiple", segmenter: PageSegmenter | None = None,
        model: str | None = None, padding_color: InspectionPaddingColor = "white",
        upscale: bool = False, contrast: int = Query(100, ge=100, le=300),
        preprocess_before_split: bool = False,
    ) -> JSONResponse:
        return await process_upload(
            request, model, partial(
                inspect_image, mode=mode, segmenter=segmenter, transcriber=transcriber,
                padding_color=padding_color, upscale=upscale, contrast=contrast,
                preprocess_before_split=preprocess_before_split,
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
    async def transcribe_segmentation(
        id: str, model: str | None = None, settings: InferenceSettings = Depends(inference_settings),
    ) -> JSONResponse:
        async with inference_slot:
            cached = segmentations.get(id)
            if cached is None:
                return error(410, "segmentation_expired", "Ảnh cắt đã hết hạn. Hãy tách dòng lại.")
            return await run_in_threadpool(recognize_cached_crops, cached.crops, model, transcriber, settings)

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
