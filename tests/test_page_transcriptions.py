from base64 import b64decode
from io import BytesIO
from time import sleep

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from lab3 import transcriber
from lab3 import app
from lab3.app import MAX_IMAGE_BYTES, create_app
from lab3.page_layout import PageLayout, detect_lines


@pytest.fixture(autouse=True)
def use_test_detector(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(app.PAGE_SEGMENTERS, "ocr-space", detect_lines)


def page_image() -> Image.Image:
    image = Image.new("L", (1800, 1300), "white")
    ink = ImageDraw.Draw(image)
    for line, top in enumerate((180, 500, 820)):
        for left in range(180, 1420, 55):
            ink.rectangle((left, top, left + 25, top + 45), fill=30 + 40 * line)
        # Detached punctuation before, after, and above the body.
        for x, y in ((145, top + 48), (1450, top + 50), (195, top - 17)):
            ink.rectangle((x, y, x + 8, y + 7), fill=30 + 40 * line)
        for x in (390, 820):
            ink.rectangle((x, top + 52, x + 26, top + 57), fill=30 + 40 * line)
    return image


def upload(image: Image.Image, format: str = "PNG", **kwargs) -> dict[str, tuple[str, bytes]]:
    stream = BytesIO()
    image.save(stream, format=format, **kwargs)
    return {"file": ("page", stream.getvalue())}


@pytest.mark.parametrize("angle", [0, 4, -4])
def test_page_deskews_and_crops_at_full_resolution_in_reading_order(angle: int) -> None:
    page = page_image().rotate(angle, expand=True, fillcolor=255)
    seen = []

    def recognize(crop: Image.Image) -> str:
        ink = crop.point(lambda shade: 255 if shade < 150 else 0)
        left, top, right, bottom = ink.getbbox()
        assert right - left >= 1290
        assert 55 < bottom - top < 110
        assert crop.width > 1200
        assert left > 0 and top > 0 and right < crop.width and bottom < crop.height
        histogram = crop.histogram()
        body_color = max(range(150), key=histogram.__getitem__)
        seen.append(round(body_color / 10) * 10)
        return f"line {len(seen)}"

    with TestClient(create_app(recognize)) as client:
        response = client.post("/api/page-transcriptions?segmenter=ocr-space", files=upload(page, "JPEG" if angle else "PNG"))

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    lines = response.json()["lines"]
    assert [line["number"] for line in lines] == [1, 2, 3]
    assert [line["transcript"] for line in lines] == ["line 1", "line 2", "line 3"]
    assert all("crop_preview" not in line for line in lines)
    assert seen == [30, 70, 110]
    previous = 0
    for left, top, right, bottom in (line["box"] for line in lines):
        assert 0 <= left < right <= page.width
        assert previous <= top < bottom <= page.height
        previous = bottom
    if not angle:
        for line, ink_top in zip(lines, (180, 500, 820), strict=True):
            left, top, right, bottom = line["box"]
            assert left < 145 < 1458 < right
            assert top < ink_top - 17 < ink_top + 57 < bottom


def test_opt_in_crop_previews_match_the_model_inputs_even_when_a_line_fails() -> None:
    model_sizes = []

    def transcribe(crop: Image.Image) -> str:
        model_sizes.append(crop.size)
        if len(model_sizes) == 2:
            raise RuntimeError("failed line")
        return "line"

    with TestClient(create_app(transcribe)) as client:
        response = client.post("/api/page-transcriptions?segmenter=ocr-space&include_crops=true", files=upload(page_image()))

    assert response.status_code == 200
    lines = response.json()["lines"]
    assert [line.get("error") for line in lines] == [None, "inference_failed", None]
    for line, model_size in zip(lines, model_sizes, strict=True):
        media_type, encoded = line["crop_preview"].split(",", 1)
        assert media_type == "data:image/jpeg;base64"
        data = b64decode(encoded, validate=True)
        assert len(data) < 64_000
        with Image.open(BytesIO(data)) as preview:
            assert preview.format == "JPEG"
            assert preview.width <= 1200 < model_size[0]
            assert preview.width / preview.height == pytest.approx(model_size[0] / model_size[1], rel=0.02)
            histogram = preview.histogram()
            assert max(range(150), key=histogram.__getitem__) == pytest.approx(30 + (line["number"] - 1) * 40, abs=3)


def test_changing_model_recognizes_the_same_crops_without_running_detection_again(monkeypatch) -> None:
    detections = []
    model_inputs = []
    crop_calls = []
    original_crop = PageLayout.crop

    def detect(image: Image.Image) -> PageLayout:
        detections.append(image.size)
        return detect_lines(image)

    def crop(layout: PageLayout, box):
        crop_calls.append(box)
        return original_crop(layout, box)

    def model_factory(model: str):
        def recognize(image: Image.Image) -> str:
            model_inputs.append((model, image))
            return model
        return recognize

    monkeypatch.setitem(app.PAGE_SEGMENTERS, "ocr-space", detect)
    monkeypatch.setattr(PageLayout, "crop", crop)
    monkeypatch.setattr(app, "get_transcriber", model_factory)
    with TestClient(create_app()) as client:
        response = client.post("/api/page-segmentations?segmenter=ocr-space", files=upload(page_image()))
        assert response.status_code == 200
        assert response.headers["cache-control"] == "no-store"
        result = response.json()
        assert all("crop_preview" in line and "transcript" not in line for line in result["lines"])
        assert not model_inputs
        route = f"/api/page-segmentations/{result['id']}"
        for model in ("m1", "m4-local"):
            response = client.post(f"{route}/transcriptions?model={model}")
            assert response.status_code == 200
            assert [line["transcript"] for line in response.json()["lines"]] == [model] * 3
            assert [line["box"] for line in response.json()["lines"]] == [line["box"] for line in result["lines"]]
        assert client.delete(route).status_code == 204
        expired = client.post(f"{route}/transcriptions?model=m1")
        assert (expired.status_code, expired.json()["code"]) == (410, "segmentation_expired")

    assert detections == [(1800, 1300)]
    assert len(crop_calls) == 3
    assert [model for model, _ in model_inputs] == ["m1"] * 3 + ["m4-local"] * 3
    assert all(first is second for (_, first), (_, second) in zip(model_inputs[:3], model_inputs[3:], strict=True))


def test_segmentation_expires_without_calling_the_model(monkeypatch) -> None:
    monkeypatch.setattr(app, "SEGMENTATION_TTL", 0.05)
    with TestClient(create_app(lambda _: pytest.fail("Expired crop reached the model"))) as client:
        segmentation = client.post("/api/page-segmentations?segmenter=ocr-space", files=upload(page_image()))
        assert segmentation.status_code == 200
        sleep(0.1)
        response = client.post(f"/api/page-segmentations/{segmentation.json()['id']}/transcriptions")
    assert response.status_code == 410


@pytest.mark.parametrize("mode,color", [("L", 255), ("RGBA", (0, 0, 0, 0))])
def test_blank_page_reports_no_lines(mode: str, color: int | tuple) -> None:
    with TestClient(create_app(lambda _: pytest.fail("Blank page reached OCR"))) as client:
        response = client.post("/api/page-transcriptions?segmenter=ocr-space", files=upload(Image.new(mode, (400, 500), color)))
    assert (response.status_code, response.json()["code"]) == (422, "no_lines")


@pytest.mark.parametrize("line_error", ["inference_failed", "empty_transcript"])
def test_page_selects_one_checkpoint_and_keeps_successes_after_line_errors(
    tmp_path, monkeypatch: pytest.MonkeyPatch, line_error: str,
) -> None:
    checkpoint = tmp_path / "M4" / "local" / "best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.touch()
    monkeypatch.setattr(transcriber, "CHECKPOINTS", tmp_path)
    loaded = []
    calls = 0

    def recognize(_: Image.Image) -> str:
        nonlocal calls
        calls += 1
        if calls == 2:
            if line_error == "inference_failed":
                raise RuntimeError("private model diagnostic")
            return "   "
        return "First\nline" if calls == 1 else "Third line"

    def load_model(path):
        loaded.append(path)
        return recognize

    monkeypatch.setattr(transcriber, "load_model", load_model)
    with TestClient(create_app()) as client:
        files = upload(page_image())
        response = client.post("/api/page-transcriptions?segmenter=ocr-space&model=m4-local", files=files)
        unavailable = client.post("/api/page-transcriptions?segmenter=ocr-space&model=m2", files=files)

    assert loaded == [checkpoint.resolve()]
    assert calls == 3
    assert response.status_code == 200
    assert "private model diagnostic" not in response.text
    lines = response.json()["lines"]
    assert [line["number"] for line in lines] == [1, 2, 3]
    assert [{key: value for key, value in line.items() if key != "box"} for line in lines] == [
        {"number": 1, "transcript": "First line"},
        {"number": 2, "error": line_error},
        {"number": 3, "transcript": "Third line"},
    ]
    assert (unavailable.status_code, unavailable.json()["code"]) == (503, "model_unavailable")


def test_page_exif_orientation_preserves_reading_order_and_source_coordinates() -> None:
    stored = page_image().transpose(Image.Transpose.ROTATE_90)
    exif = Image.Exif()
    exif[274] = 6
    with TestClient(create_app(lambda _: "line")) as client:
        response = client.post("/api/page-transcriptions?segmenter=ocr-space", files=upload(stored, "JPEG", exif=exif))

    assert response.status_code == 200
    assert len(response.json()["lines"]) == 3
    for line, ink_x in zip(response.json()["lines"], (180, 500, 820), strict=True):
        left, top, right, bottom = line["box"]
        assert 0 <= left < ink_x < right <= stored.width
        assert 0 <= top < stored.height - 1450 < stored.height - 145 < bottom <= stored.height


def test_page_uses_existing_upload_limit() -> None:
    with TestClient(create_app(lambda _: pytest.fail("Oversized page reached OCR"))) as client:
        response = client.post(
            "/api/page-transcriptions?segmenter=ocr-space", files={"file": ("big.png", b"x" * (MAX_IMAGE_BYTES + 1))},
        )
    assert (response.status_code, response.json()["code"]) == (413, "image_too_large")
