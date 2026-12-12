import json
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from lab3 import app, kraken_layout


@pytest.fixture(autouse=True)
def local_detectors_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OCR_SPACE_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_DOCUMENT_INTELLIGENCE_KEY", raising=False)
    monkeypatch.setenv("LAB3_KRAKEN_COMMAND", "/missing/kraken")


def upload(image: Image.Image) -> dict[str, tuple[str, bytes]]:
    with BytesIO() as stream:
        image.save(stream, "PNG")
        return {"file": ("page.png", stream.getvalue())}


def test_projection_segments_and_recognizes_cached_crops() -> None:
    seen: list[int] = []

    def recognize(crop: Image.Image) -> str:
        seen.append(crop.getextrema()[0])
        return f"line {len(seen)}"

    with Image.new("L", (360, 260), 230) as page, TestClient(app.create_app(recognize)) as client:
        draw = ImageDraw.Draw(page)
        for top, shade in ((40, 25), (105, 55), (170, 85)):
            for left in range(28, 330, 24):
                draw.rectangle((left, top, left + 12, top + 8), fill=shade)
        draw.line((0, 230, 359, 230), fill=216, width=2)

        assert client.get("/api/page-segmenters").json() == ["projection"]
        response = client.post("/api/page-segmentations?segmenter=projection", files=upload(page))
        assert response.status_code == 200
        segmented = response.json()
        lines = segmented["lines"]
        assert [line["number"] for line in lines] == [1, 2, 3]
        for line, expected_row in zip(lines, (44, 109, 174), strict=True):
            assert line["box"][1] <= expected_row < line["box"][3]
            assert line["crop_preview"].startswith("data:image/jpeg;base64,")
        assert not seen

        response = client.post(f"/api/page-segmentations/{segmented['id']}/transcriptions")
        assert response.status_code == 200
        assert [line["transcript"] for line in response.json()["lines"]] == ["line 1", "line 2", "line 3"]
        assert seen == [25, 55, 85]


def test_projection_reports_no_lines_on_blank_page() -> None:
    with Image.new("L", (400, 500), 255) as page, TestClient(app.create_app()) as client:
        response = client.post("/api/page-segmentations?segmenter=projection", files=upload(page))
    assert (response.status_code, response.json()["code"]) == (422, "no_lines")


def test_kraken_scales_polygons_and_masks_non_line_pixels(monkeypatch: pytest.MonkeyPatch) -> None:
    def run(command: list[str], *, check: bool, timeout: int, **kwargs) -> None:
        assert command[0] == "/installed/kraken"
        assert command[-2:] == ["segment", "-bl"]
        assert check and timeout > 0
        preview_index = command.index("-i") + 1
        with Image.open(command[preview_index]) as preview:
            assert preview.size == (1800, 450)
        Path(command[preview_index + 1]).write_text(json.dumps({"lines": [
            {"boundary": [[10, 10], [110, 60], [110, 75], [10, 25]]},
        ]}), encoding="utf-8")

    def recognize(crop: Image.Image) -> str:
        assert crop.size == (201, 131)
        assert crop.getpixel((100, 66)) == 85
        assert crop.getpixel((0, 130)) == 255
        return "line from polygon"

    monkeypatch.setattr(kraken_layout, "which", lambda _: "/installed/kraken")
    monkeypatch.setattr(kraken_layout.subprocess, "run", run)
    with Image.new("L", (3600, 900), 85) as page, TestClient(app.create_app(recognize)) as client:
        assert client.get("/api/page-segmenters").json() == ["kraken", "projection"]
        response = client.post("/api/page-transcriptions?segmenter=kraken", files=upload(page))
    assert response.status_code == 200
    assert response.json()["lines"] == [
        {"number": 1, "box": [20, 20, 221, 151], "transcript": "line from polygon"},
    ]


def test_kraken_requires_local_executable() -> None:
    with Image.new("L", (400, 500), 255) as page, TestClient(app.create_app()) as client:
        response = client.post("/api/page-segmentations?segmenter=kraken", files=upload(page))
    assert (response.status_code, response.json()["code"]) == (503, "kraken_unavailable")
