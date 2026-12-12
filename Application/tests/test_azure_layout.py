from io import BytesIO

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from lab3 import azure_layout
from lab3.app import create_app

ENDPOINT = "https://test-document-intelligence.cognitiveservices.azure.com"
RESULT_PATH = "/documentintelligence/documentModels/prebuilt-read/analyzeResults/example"


@pytest.fixture
def azure_client(monkeypatch):
    client_class = httpx.Client
    monkeypatch.setenv("AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT", ENDPOINT)
    monkeypatch.setenv("AZURE_DOCUMENT_INTELLIGENCE_KEY", "test-key")
    monkeypatch.setenv("LAB3_KRAKEN_COMMAND", "/missing/kraken")
    monkeypatch.delenv("OCR_SPACE_API_KEY", raising=False)
    monkeypatch.setattr(azure_layout, "sleep", lambda _: None)

    def install(handler):
        monkeypatch.setattr(
            azure_layout.httpx, "Client", lambda **kwargs: client_class(transport=httpx.MockTransport(handler), **kwargs),
        )

    return install


def upload(exif: bool = False):
    page = Image.new("L", (4000, 2000), 255)
    draw = ImageDraw.Draw(page)
    draw.rectangle((240, 440, 3040, 520), fill=40)
    draw.rectangle((240, 1240, 3040, 1320), fill=110)
    stream = BytesIO()
    if exif:
        tags = Image.Exif()
        tags[274] = 6
        page.transpose(Image.Transpose.ROTATE_90).save(stream, "JPEG", exif=tags)
    else:
        page.save(stream, "PNG")
    return {"file": ("page", stream.getvalue())}


@pytest.mark.parametrize("exif", [False, True])
def test_azure_page_maps_preview_polygons_to_original_crops_and_orders_lines(azure_client, exif: bool):
    requests = []
    calls = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request.method)
        assert request.headers["Ocp-Apim-Subscription-Key"] == "test-key"
        assert request.url.params["api-version"] == "2024-11-30"
        if request.method == "POST":
            assert request.url.path.endswith("/prebuilt-read:analyze")
            assert request.headers["Content-Type"] == "image/jpeg"
            assert len(request.content) < azure_layout.AZURE_MAX_BYTES
            with Image.open(BytesIO(request.content)) as preview:
                assert preview.size == (3200, 1600)
                assert not preview.getexif()
            return httpx.Response(202, headers={"Operation-Location": ENDPOINT + RESULT_PATH + "?api-version=2024-11-30"})
        if requests.count("GET") == 1:
            return httpx.Response(200, json={"status": "running"})
        return httpx.Response(200, json={
            "status": "succeeded", "analyzeResult": {"pages": [{
                "width": 3200, "height": 1600, "lines": [
                    {"content": "Azure OCR ignored", "polygon": [192, 992, 2432, 992, 2432, 1056, 192, 1056]},
                    {"content": "Azure OCR ignored", "polygon": [192, 352, 2432, 352, 2432, 416, 192, 416]},
                ],
            }]},
        })

    def transcribe(crop: Image.Image) -> str:
        assert crop.mode == "L" and crop.size == (2800, 80)
        calls.append(crop.getpixel((crop.width // 2, crop.height // 2)))
        return f"local line {len(calls)}"

    azure_client(handle)
    with TestClient(create_app(transcribe)) as client:
        assert client.get("/api/page-segmenters").json() == ["azure", "projection"]
        response = client.post("/api/page-transcriptions?segmenter=azure&model=m3", files=upload(exif))
    assert response.status_code == 200
    assert requests == ["POST", "GET", "GET"]
    assert calls == [40, 110]
    lines = response.json()["lines"]
    assert [line["transcript"] for line in lines] == ["local line 1", "local line 2"]
    assert [line["number"] for line in lines] == [1, 2]
    assert lines[0]["box"] == ([440, 960, 520, 3760] if exif else [240, 440, 3040, 520])


@pytest.mark.parametrize(("case", "expected"), [
    ("blank", (422, "no_lines")),
    ("rate", (429, "azure_rate_limited")),
    ("timeout", (504, "azure_timeout")),
    ("other_host", (502, "azure_failed")),
    ("bad_polygon", (502, "azure_failed")),
])
def test_azure_errors_are_scoped_to_the_request(azure_client, case, expected):
    def handle(request: httpx.Request) -> httpx.Response:
        assert request.url.host == httpx.URL(ENDPOINT).host
        if case == "rate":
            return httpx.Response(429, text="private provider details")
        if case == "timeout":
            raise httpx.ReadTimeout("private provider details")
        if case == "other_host":
            return httpx.Response(202, headers={"Operation-Location": "https://example.invalid" + RESULT_PATH})
        if request.method == "POST":
            return httpx.Response(202, headers={"Operation-Location": ENDPOINT + RESULT_PATH})
        page = {"width": 3200, "height": 1600}
        if case == "bad_polygon":
            page["lines"] = [{"polygon": [1, 2]}]
        return httpx.Response(200, json={"status": "succeeded", "analyzeResult": {"pages": [page]}})

    azure_client(handle)
    with TestClient(create_app(lambda _: pytest.fail("Failed Azure request reached local OCR"))) as client:
        response = client.post("/api/page-transcriptions?segmenter=azure", files=upload())
    assert (response.status_code, response.json()["code"]) == expected
    assert "private provider details" not in response.text


def test_azure_is_opt_in_and_requires_configuration(azure_client, monkeypatch):
    azure_client(lambda _: pytest.fail("An unspecified or unconfigured detector sent a request to Azure"))
    with TestClient(create_app(lambda _: "local line")) as client:
        unspecified = client.post("/api/page-transcriptions", files=upload())
        monkeypatch.delenv("AZURE_DOCUMENT_INTELLIGENCE_KEY")
        assert client.get("/api/page-segmenters").json() == ["projection"]
        unavailable = client.post("/api/page-transcriptions?segmenter=azure", files=upload())
    assert unspecified.status_code == 422
    assert (unavailable.status_code, unavailable.json()["code"]) == (503, "azure_unavailable")


def test_slanted_azure_polygon_yields_an_enclosing_rectangle():
    image = Image.new("L", (1000, 500), 255)
    points = [(100, 100), (900, 180), (900, 210), (100, 130)]
    ImageDraw.Draw(image).polygon(points, fill=20)
    page = azure_layout.ReadPage(width=1000, height=500, lines=[
        azure_layout.ReadLine(polygon=tuple(value for point in points for value in point)),
    ])
    layout = azure_layout.layout_from_polygons(image, 1, page)
    box, = layout.lines
    assert layout.source_box(box) == (100, 100, 900, 210)
    with layout.crop(box) as crop, image.crop(box) as expected:
        assert crop.size == (800, 110)
        assert crop.tobytes() == expected.tobytes()


def test_azure_separates_overlapping_line_polygons_at_a_straight_boundary():
    image = Image.new("L", (400, 120), 255)
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 27, 360, 42), fill=30)
    draw.rectangle((40, 65, 360, 82), fill=90)
    page = azure_layout.ReadPage(width=400, height=120, lines=[
        azure_layout.ReadLine(polygon=(40, 20, 360, 20, 360, 77, 40, 77)),
        azure_layout.ReadLine(polygon=(40, 37, 360, 37, 360, 90, 40, 90)),
    ])
    layout = azure_layout.layout_from_polygons(image, 1, page)
    upper, lower = layout.lines
    assert upper.bottom == lower.top
    with layout.crop(upper) as first, layout.crop(lower) as second:
        assert first.histogram()[90] == 0
        assert second.histogram()[30] == 0


def test_azure_preview_reduces_large_payload(monkeypatch):
    monkeypatch.setattr(azure_layout, "AZURE_MAX_BYTES", 50_000)
    with Image.effect_noise((1000, 800), 100) as page:
        data = azure_layout.preview_bytes(page)
    assert len(data) < 50_000
    with Image.open(BytesIO(data)) as preview:
        assert preview.width < 1000 and preview.height < 800
