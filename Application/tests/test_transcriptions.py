from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from lab3.app import MAX_IMAGE_BYTES, MAX_REQUEST_BYTES, create_app
from lab3 import transcriber


def image_bytes(format: str = "PNG") -> bytes:
    stream = BytesIO()
    with Image.new("RGB", (12, 8), "white") as image:
        image.save(stream, format=format)
    return stream.getvalue()


@pytest.mark.parametrize("format", ["PNG", "JPEG"])
def test_decodes_image_and_returns_one_line(format: str) -> None:
    def fake_transcriber(image: Image.Image) -> str:
        assert image.mode == "L"
        assert image.size == (12, 8)
        return "First\nline"

    with TestClient(create_app(fake_transcriber)) as client:
        response = client.post("/api/transcriptions", files={"file": ("line", image_bytes(format))})
    assert response.status_code == 200
    assert response.json() == {"transcript": "First line"}
    assert response.headers["cache-control"] == "no-store"


@pytest.mark.parametrize(
    ("payload", "status", "code"),
    [
        (b"\xff\xd8bad image", 422, "invalid_image"),
        (image_bytes("GIF"), 415, "unsupported_format"),
        (b"", 422, "invalid_image"),
    ],
)
def test_file_errors_come_from_image_bytes(payload: bytes, status: int, code: str) -> None:
    with TestClient(create_app(lambda _: pytest.fail("Invalid upload reached OCR"))) as client:
        response = client.post("/api/transcriptions", files={"file": ("image.png", payload, "image/png")})
    assert response.status_code == status
    assert response.json()["code"] == code


def test_file_size_and_request_size_limits() -> None:
    # Ignore declared length and exercise the streaming cap too.
    with TestClient(create_app(lambda _: pytest.fail("Oversized upload reached OCR"))) as client:
        file_response = client.post("/api/transcriptions", files={"file": ("big.png", b"x" * (MAX_IMAGE_BYTES + 1))})
        stream_response = client.post(
            "/api/transcriptions",
            content=iter([b"--batch\r\n", b"x" * MAX_REQUEST_BYTES]),
            headers={"content-type": "multipart/form-data; boundary=batch"},
        )
    for response in (file_response, stream_response):
        assert response.status_code == 413
        assert response.json()["code"] == "image_too_large"


def test_missing_model_and_empty_result(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LAB3_HTR_CHECKPOINT", raising=False)
    files = {"file": ("line.png", image_bytes())}
    with TestClient(create_app()) as client:
        unavailable = client.post("/api/transcriptions", files=files)
    with TestClient(create_app(lambda _: " ")) as client:
        empty = client.post("/api/transcriptions", files=files)
    assert (unavailable.status_code, unavailable.json()["code"]) == (503, "model_unavailable")
    assert (empty.status_code, empty.json()["code"]) == (422, "empty_transcript")


def test_inference_failure_is_local_to_one_request() -> None:
    def fake_transcriber(image: Image.Image) -> str:
        if image.getpixel((0, 0)) == 255:
            raise RuntimeError("private model diagnostic")
        return "Retry worked"

    stream = BytesIO()
    with Image.new("L", (12, 8)) as image:
        image.save(stream, format="PNG")

    with TestClient(create_app(fake_transcriber)) as client:
        failed = client.post("/api/transcriptions", files={"file": ("line.png", image_bytes())})
        next_image = client.post("/api/transcriptions", files={"file": ("line.png", stream.getvalue())})
    assert failed.status_code == 500
    assert failed.json()["code"] == "inference_failed"
    assert "private model diagnostic" not in failed.text
    assert next_image.json() == {"transcript": "Retry worked"}


def test_model_selection_uses_local_catalog(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    for relative in ("M2/best.pt", "M3/best.pt", "M4/local/best.pt", "custom.pt"):
        checkpoint = tmp_path / relative
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.touch()

    monkeypatch.setattr(transcriber, "CHECKPOINTS", tmp_path)
    monkeypatch.setattr(transcriber, "load_model", lambda path: lambda _: path.relative_to(tmp_path).as_posix())
    monkeypatch.delenv("LAB3_HTR_CHECKPOINT", raising=False)
    files = {"file": ("line.png", image_bytes(), "image/png")}

    with TestClient(create_app()) as client:
        assert client.get("/api/models").json() == {
            "models": ["m2", "m3", "m4-local"], "default_model": "m3",
        }
        monkeypatch.setenv("LAB3_HTR_CHECKPOINT", str(tmp_path / "M2/best.pt"))
        assert client.get("/api/models").json()["default_model"] == "m2"
        assert client.post("/api/transcriptions", files=files).json() == {"transcript": "M2/best.pt"}
        assert client.post("/api/transcriptions?model=m4-local", files=files).json() == {"transcript": "M4/local/best.pt"}
        for unavailable in ("m1", "../../custom.pt"):
            response = client.post("/api/transcriptions", params={"model": unavailable}, files=files)
            assert response.status_code == 503
            assert response.json()["code"] == "model_unavailable"

        monkeypatch.setenv("LAB3_HTR_CHECKPOINT", str(tmp_path / "custom.pt"))
        assert client.get("/api/models").json() == {
            "models": ["m2", "m3", "m4-local", "configured"], "default_model": "configured",
        }
        assert client.post("/api/transcriptions?model=configured", files=files).json() == {"transcript": "custom.pt"}
