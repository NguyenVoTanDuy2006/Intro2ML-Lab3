from collections.abc import Callable
from io import BytesIO

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from lab3 import ocr_space_layout
from lab3.app import create_app


@pytest.fixture
def mock_ocr_space(monkeypatch: pytest.MonkeyPatch):
    client_class = httpx.Client
    monkeypatch.setenv("OCR_SPACE_API_KEY", "test-ocr-space-key")
    monkeypatch.delenv("AZURE_DOCUMENT_INTELLIGENCE_KEY", raising=False)

    def install(handler: Callable[[httpx.Request], httpx.Response]) -> None:
        monkeypatch.setattr(
            ocr_space_layout.httpx, "Client",
            lambda **kwargs: client_class(transport=httpx.MockTransport(handler), **kwargs),
        )

    return install


def upload(exif: bool = False) -> dict:
    page = Image.new("L", (3600, 1800), "white")
    draw = ImageDraw.Draw(page)
    for top, shade in ((340, 30), (1040, 90)):
        draw.rectangle((220, top, 1260, top + 72), fill=shade)
        draw.rectangle((1560, top, 2940, top + 72), fill=shade)
    stream = BytesIO()
    if exif:
        tags = Image.Exif()
        tags[274] = 6
        page.transpose(Image.Transpose.ROTATE_90).save(stream, "JPEG", exif=tags)
    else:
        page.save(stream, "PNG")
    return {"file": ("page", stream.getvalue())}


def overlay_reply(lines: list[dict], parsed_text: str = "Provider transcript") -> dict:
    return {
        "OCRExitCode": "1",
        "IsErroredOnProcessing": False,
        "ParsedResults": [{
            "FileParseExitCode": 1, "ParsedText": parsed_text, "TextOverlay": {"Lines": lines},
        }],
    }


def sent_jpeg(request: httpx.Request) -> bytes:
    start = request.content.index(b"\xff\xd8")
    end = request.content.index(b"\xff\xd9", start) + 2
    return request.content[start:end]


@pytest.mark.parametrize("exif", [False, True])
def test_ocr_space_uses_only_overlay_geometry_and_crops_at_original_resolution(mock_ocr_space, exif: bool):
    used_shades = []

    def recognize(crop: Image.Image) -> str:
        assert crop.width > 2700
        assert crop.getpixel((0, 0)) == 255
        used_shades.append(crop.getpixel((100, crop.height // 2)))
        if len(used_shades) == 1:
            return "Local checkpoint line"
        raise RuntimeError("private inference error")

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.method == "POST"
        assert str(request.url) == ocr_space_layout.ENDPOINT
        assert request.headers["apikey"] == "test-ocr-space-key"
        assert "Ocp-Apim-Subscription-Key" not in request.headers
        assert b'name="OCREngine"\r\n\r\n3' in request.content
        assert b'name="isOverlayRequired"\r\n\r\ntrue' in request.content
        assert b'name="detectOrientation"\r\n\r\nfalse' in request.content
        assert b'name="scale"\r\n\r\nfalse' in request.content
        data = sent_jpeg(request)
        assert len(data) < 1_000_000
        with Image.open(BytesIO(data)) as preview:
            assert preview.size == (1800, 900)
            assert not preview.getexif()
        return httpx.Response(200, json=overlay_reply([
            {"Words": [
                {"Left": 780, "Top": top, "Width": 690, "Height": 36},
                {"Left": 110, "Top": top, "Width": 520, "Height": 36},
            ]}
            for top in (520, 170)
        ]))

    mock_ocr_space(respond)
    with TestClient(create_app(recognize)) as client:
        assert client.get("/api/page-segmenters").json() == ["ocr-space"]
        response = client.post("/api/page-transcriptions?model=m3&segmenter=ocr-space", files=upload(exif))
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert used_shades == [30, 90]
    lines = response.json()["lines"]
    assert lines[0] == {
        "number": 1, "box": [318, 636, 434, 3402] if exif else [198, 318, 2964, 434],
        "transcript": "Local checkpoint line",
    }
    assert lines[1]["number"] == 2
    assert lines[1]["error"] == "inference_failed"


def test_ocr_space_maps_a_deskewed_preview_back_to_the_original(mock_ocr_space):
    page = Image.new("L", (1000, 450), 255)
    ImageDraw.Draw(page).polygon([(100, 100), (900, 156), (900, 181), (100, 125)], fill=20)

    def respond(request: httpx.Request) -> httpx.Response:
        with Image.open(BytesIO(sent_jpeg(request))) as preview:
            left, top, right, bottom = preview.point(lambda shade: 255 if shade < 150 else 0).getbbox()
        assert bottom - top <= 29
        return httpx.Response(200, json=overlay_reply([
            {"Words": [{"Left": left, "Top": top, "Width": right - left, "Height": bottom - top}]},
        ]))

    mock_ocr_space(respond)
    layout = ocr_space_layout.detect_ocr_space_lines(page)
    box, = layout.lines
    assert layout.slope == pytest.approx(0.07, abs=0.005)
    left, top, right, bottom = layout.source_box(box)
    assert left < 100 < 900 < right
    assert top < 100 < 181 < bottom
    with layout.crop(box) as crop:
        _, ink_top, _, ink_bottom = crop.point(lambda shade: 255 if shade < 150 else 0).getbbox()
    assert ink_bottom - ink_top <= 29


def test_overlay_cropped_mid_word_is_extended_to_include_nearby_ink():
    mask = Image.new("L", (300, 120), 0)
    draw = ImageDraw.Draw(mask)
    draw.rectangle((40, 20, 89, 42), fill=255)
    draw.rectangle((95, 20, 105, 42), fill=255)
    draw.rectangle((112, 20, 115, 38), fill=255)
    draw.rectangle((142, 20, 150, 42), fill=255)
    draw.rectangle((116, 55, 154, 75), fill=255)

    assert ocr_space_layout.extend_line_ink(mask, 40, 20, 84, 43) == (40, 116)


def test_overlapping_provider_boxes_crop_one_row_each(mock_ocr_space):
    page = Image.new("L", (450, 230), 255)
    draw = ImageDraw.Draw(page)
    for top, shade in ((44, 28), (101, 82), (158, 130)):
        for x in range(40, 400, 35):
            draw.rectangle((x, top + (x // 50) % 3, x + 20, top + 18), fill=shade)
    # The API word boxes overlap by 21 px, even though there are three distinct rows.
    bodies = [
        {"Words": [{"Left": 40, "Top": top, "Width": 365, "Height": 78}]}
        for top in (157 - 30, 43 - 30, 100 - 30)
    ]
    mock_ocr_space(lambda _: httpx.Response(200, json=overlay_reply(bodies)))

    layout = ocr_space_layout.detect_ocr_space_lines(page)
    assert len(layout.lines) == 3
    assert layout.bands is not None
    for box, shade in zip(layout.lines, (28, 82, 130), strict=True):
        with layout.crop(box) as crop:
            histogram = crop.histogram()
            assert histogram[shade] > 2000
            assert all(histogram[other] == 0 for other in (28, 82, 130) if other != shade)


def test_dense_overlay_recovers_missing_row_and_filters_footer_artifacts(mock_ocr_space):
    page = Image.new("L", (420, 248), 235)
    draw = ImageDraw.Draw(page)
    shades = list(range(25, 32))
    for center, shade in zip(range(60, 181, 20), shades, strict=True):
        for x in range(48, 370, 21):
            draw.ellipse((x, center - 5, x + 12, center + 5), fill=shade)
    draw.rectangle((49, 199, 125, 207), fill=42)
    draw.rectangle((122, 224, 355, 231), fill=43)
    draw.rectangle((22, 219, 103, 225), fill=255)

    def line(left, top, width, height, text=""):
        return {"Words": [{"Left": left, "Top": top, "Width": width, "Height": height, "WordText": text}]}

    bodies = [line(47, center - 21, 322, 42) for center in (60, 83, 106, 130, 154, 178)]
    bodies.extend([
        line(48, 188, 79, 24), line(48, 198, 79, 11),
        line(122, 219, 234, 18), line(22, 219, 82, 9, "A SHOT ON OPPO"),
    ])
    mock_ocr_space(lambda _: httpx.Response(200, json=overlay_reply(bodies)))

    layout = ocr_space_layout.detect_ocr_space_lines(page)
    expected = [*shades, 42, 43]
    for box, shade in zip(layout.lines, expected, strict=True):
        with layout.crop(box) as crop:
            histogram = crop.histogram()
            assert histogram[shade] > 500
            assert all(histogram[other] == 0 for other in expected if other != shade)
    assert layout.lines[-2].bottom <= 219


@pytest.mark.parametrize(("case", "expected"), [
    ("empty", (422, "no_lines")),
    ("quota", (429, "ocr_space_rate_limited")),
    ("http_quota", (429, "ocr_space_rate_limited")),
    ("invalid_key", (503, "ocr_space_auth")),
    ("timeout", (504, "ocr_space_timeout")),
    ("page_timeout", (504, "ocr_space_timeout")),
    ("missing_overlay", (502, "ocr_space_failed")),
    ("bad_coordinates", (502, "ocr_space_failed")),
])
def test_ocr_space_handles_http_and_provider_errors(mock_ocr_space, case, expected):
    def respond(_: httpx.Request) -> httpx.Response:
        match case:
            case "empty":
                return httpx.Response(200, json=overlay_reply([], ""))
            case "quota" | "invalid_key":
                message = "Monthly rate limit reached" if case == "quota" else "API key is invalid"
                return httpx.Response(200, json={
                    "OCRExitCode": 4, "IsErroredOnProcessing": True, "ErrorMessage": [message, "private details"],
                })
            case "http_quota":
                return httpx.Response(429, text="private details")
            case "timeout":
                raise httpx.ReadTimeout("private details")
            case "page_timeout":
                return httpx.Response(200, json={
                    "OCRExitCode": 3, "IsErroredOnProcessing": True,
                    "ParsedResults": [{"FileParseExitCode": -20}],
                })
            case "missing_overlay":
                payload = overlay_reply([])
                payload["ParsedResults"][0]["TextOverlay"] = None
                return httpx.Response(200, json=payload)
            case _:
                return httpx.Response(200, json=overlay_reply([
                    {"Words": [{"Left": "NaN", "Top": 15, "Width": 10, "Height": 5}]},
                ]))

    mock_ocr_space(respond)
    with TestClient(create_app(lambda _: pytest.fail("Invalid OCR.space result reached local OCR"))) as client:
        response = client.post("/api/page-transcriptions?segmenter=ocr-space", files=upload())
    assert (response.status_code, response.json()["code"]) == expected
    assert "private details" not in response.text


def test_ocr_space_configuration_is_independent_of_azure(mock_ocr_space, monkeypatch: pytest.MonkeyPatch):
    mock_ocr_space(lambda _: pytest.fail("Unsupported and unconfigured requests must not access a provider"))
    with TestClient(create_app(lambda _: "Local checkpoint line")) as client:
        for route in ("/api/page-transcriptions", "/api/page-segmentations"):
            for query in ("", "?segmenter=local"):
                assert client.post(route + query, files=upload()).status_code == 422
        monkeypatch.setenv("AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT", "https://example.cognitiveservices.azure.com")
        monkeypatch.setenv("AZURE_DOCUMENT_INTELLIGENCE_KEY", "test-azure-key")
        assert client.get("/api/page-segmenters").json() == ["ocr-space", "azure"]
        monkeypatch.delenv("OCR_SPACE_API_KEY")
        assert client.get("/api/page-segmenters").json() == ["azure"]
        response = client.post("/api/page-transcriptions?segmenter=ocr-space", files=upload())
    assert (response.status_code, response.json()["code"]) == (503, "ocr_space_unavailable")
