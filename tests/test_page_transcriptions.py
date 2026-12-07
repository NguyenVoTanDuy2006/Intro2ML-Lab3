from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from lab3 import transcriber
from lab3.app import MAX_IMAGE_BYTES, create_app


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
        response = client.post("/api/page-transcriptions", files=upload(page, "JPEG" if angle else "PNG"))

    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    lines = response.json()["lines"]
    assert [line["number"] for line in lines] == [1, 2, 3]
    assert [line["transcript"] for line in lines] == ["line 1", "line 2", "line 3"]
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


@pytest.mark.parametrize("mode,color", [("L", 255), ("RGBA", (0, 0, 0, 0))])
def test_blank_page_reports_no_lines(mode: str, color: int | tuple) -> None:
    with TestClient(create_app(lambda _: pytest.fail("Blank page reached OCR"))) as client:
        response = client.post("/api/page-transcriptions", files=upload(Image.new(mode, (400, 500), color)))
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
        response = client.post("/api/page-transcriptions?model=m4-local", files=files)
        unavailable = client.post("/api/page-transcriptions?model=m2", files=files)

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
        response = client.post("/api/page-transcriptions", files=upload(stored, "JPEG", exif=exif))

    assert response.status_code == 200
    assert len(response.json()["lines"]) == 3
    for line, ink_x in zip(response.json()["lines"], (180, 500, 820), strict=True):
        left, top, right, bottom = line["box"]
        assert 0 <= left < ink_x < right <= stored.width
        assert 0 <= top < stored.height - 1450 < stored.height - 145 < bottom <= stored.height


def test_page_uses_existing_upload_limit() -> None:
    with TestClient(create_app(lambda _: pytest.fail("Oversized page reached OCR"))) as client:
        response = client.post("/api/page-transcriptions", files={"file": ("big.png", b"x" * (MAX_IMAGE_BYTES + 1))})
    assert (response.status_code, response.json()["code"]) == (413, "image_too_large")
