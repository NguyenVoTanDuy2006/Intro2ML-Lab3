import ast
import json
from base64 import b64decode
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

torch = pytest.importorskip("torch")
transform = pytest.importorskip("skimage.transform")

from lab3.app import create_app
from lab3.ocr_model import ALPHABET, IMAGE_SIZE, M4Model, NotebookOCR, preprocess_for_inference
from lab3.transcriber import load_model


def notebook_definitions(name: str, definitions: set[str]) -> dict:
    """Run only the reference definitions, with no Kaggle or training cells."""
    root = Path(__file__).resolve().parents[2] / "notebook" / "HETR"
    path = root / ("archive/train-senocr.ipynb" if name == "train-senocr" else "train-ocr.ipynb")
    notebook = json.loads(path.read_text(encoding="utf-8"))
    nodes = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = ast.parse("".join(cell["source"]))
            nodes.extend(
                node for node in source.body
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in definitions
            )
    assert {node.name for node in nodes} == definitions
    namespace = {
        "torch": torch, "nn": torch.nn, "F": torch.nn.functional,
        "np": np, "resize": transform.resize, "ALPHABET": ALPHABET, "IMAGE_SIZE": IMAGE_SIZE,
    }
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


@pytest.fixture(scope="module")
def senocr() -> dict:
    return notebook_definitions("train-senocr", {
        "ConvBlock", "SELayer", "SimAM", "HAMVisContexNN", "WIDNN", "Bridge",
        "preprocessing", "img_resize", "decode_ctc",
    })


@pytest.fixture(scope="module")
def legacy() -> dict:
    return notebook_definitions("train-ocr", {"SELayer", "simam", "OCRModel", "preprocess"})


@pytest.fixture(scope="module", autouse=True)
def limit_cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(min(previous, 2))
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def clear_model_cache():
    yield
    load_model.cache_clear()


def line_image(height: int, width: int) -> Image.Image:
    pixels = np.random.default_rng(42).integers(0, 256, (height, width), dtype=np.uint8)
    return Image.fromarray(pixels)


def submit_image(image: Image.Image):
    stream = BytesIO()
    image.save(stream, format="PNG")
    with TestClient(create_app()) as client:
        return client.post("/api/transcriptions", files={"file": ("line.png", stream.getvalue())})


def bundle(stage: str, models: dict) -> dict:
    return {
        "metadata": {
            "stage": stage, "mode": "train", "alphabet": ALPHABET, "image_size": IMAGE_SIZE,
            "writer_to_idx": {7: 0, 24: 1}, "sen_architecture": "iam_hetr_4conv_16_32_64_128_v2",
        },
        "models": {name: model.state_dict() for name, model in models.items()},
    }


@pytest.mark.parametrize("shape", [(27, 301), (185, 440), (101, 1800)])
def test_preprocessing_matches_both_notebooks(shape, legacy, senocr) -> None:
    with line_image(*shape) as image:
        pixels = 1.0 - np.asarray(image, dtype=np.float32) / 255.0
        expected_legacy = legacy["preprocess"](pixels)
        expected_senocr = senocr["preprocessing"](pixels, data_size=IMAGE_SIZE)
        np.testing.assert_array_equal(preprocess_for_inference(image), expected_legacy)
        np.testing.assert_array_equal(preprocess_for_inference(image, senocr=True), expected_senocr)


@pytest.mark.parametrize("stage", ["ocr", "fwa"])
def test_train_senocr_checkpoint_matches_notebook_and_serves_api(stage, senocr, tmp_path, monkeypatch) -> None:
    torch.manual_seed(42)
    recognizer = senocr["HAMVisContexNN"](1, len(ALPHABET)).eval()
    with torch.no_grad():
        # Keep the greedy output deterministic and nonempty while comparing all logits.
        recognizer.dense.bias[ALPHABET.index("A")] = 2

    models = {"recognizer": recognizer}
    if stage == "fwa":
        models["sen"] = senocr["WIDNN"](1, 2, map_to_seq_hidden=32, rnn_hidden=128).eval()
        models["bridge"] = senocr["Bridge"]().eval()
        with torch.no_grad():
            for layer in (models["bridge"].ada_trans0, models["bridge"].ada_trans11, models["bridge"].ada_trans12):
                layer.bias.add_(torch.linspace(-0.4, 0.4, 32))

    path = tmp_path / "best.pt"
    torch.save(bundle(stage, models), path)
    monkeypatch.setenv("LAB3_HTR_CHECKPOINT", str(path))

    with line_image(51, 430) as image:
        tensor = torch.from_numpy(preprocess_for_inference(image, senocr=True))[None, None]
        with torch.inference_mode():
            baseline = recognizer(tensor, "", "", "", False)
            expected_logits = baseline
            if stage == "fwa":
                style = models["sen"](tensor, True)
                biases = models["bridge"](style)
                expected_logits = recognizer(tensor, *biases, True)
                assert all(torch.count_nonzero(bias).item() for bias in biases)
                assert not torch.allclose(expected_logits, baseline)
        backend = load_model(path)
        torch.testing.assert_close(backend.predict_logits(tensor), expected_logits, atol=1e-6, rtol=1e-5)
        expected_text = senocr["decode_ctc"](expected_logits)[0]
        assert backend(image) == expected_text == "A"
        response = submit_image(image)

    assert response.status_code == 200
    result = response.json()
    assert result["transcript"] == expected_text
    prefix, encoded = result["preprocessed_preview"].split(",", 1)
    assert prefix == "data:image/png;base64"
    with Image.open(BytesIO(b64decode(encoded))) as preview:
        np.testing.assert_array_equal(
            np.asarray(preview), np.rint(tensor[0, 0].numpy() * 255).astype(np.uint8),
        )
    assert load_model(path) is backend


@pytest.mark.parametrize(("ham", "visual"), [(False, False), (True, False), (True, True)])
def test_legacy_ocr_checkpoints_match_notebook(ham, visual, legacy, tmp_path) -> None:
    torch.manual_seed(42)
    reference = legacy["OCRModel"](len(ALPHABET), ham, visual).eval()
    path = tmp_path / "best.pt"
    torch.save({
        "contract": {
            "task": "ocr", "alphabet": ALPHABET, "image_size": list(IMAGE_SIZE),
            "use_ham": ham, "use_visual_context": visual,
        },
        "model": reference.state_dict(),
    }, path)
    tensor = torch.rand(1, 1, 40, 97)
    with torch.inference_mode():
        expected_logits = reference(tensor)
    torch.testing.assert_close(NotebookOCR(path).predict_logits(tensor), expected_logits)


@pytest.mark.parametrize("problem", ["missing_bridge", "sen_architecture", "image_size", "alphabet", "mode"])
def test_invalid_senocr_bundle_returns_unavailable(problem, senocr, tmp_path, monkeypatch) -> None:
    payload = bundle("fwa", {
        "recognizer": senocr["HAMVisContexNN"](1, len(ALPHABET)),
        "sen": senocr["WIDNN"](1, 2, map_to_seq_hidden=32, rnn_hidden=128),
        "bridge": senocr["Bridge"](),
    })
    if problem == "missing_bridge":
        del payload["models"]["bridge"]
    else:
        payload["metadata"][problem] = "smoke" if problem == "mode" else "incompatible"
    path = tmp_path / "invalid.pt"
    torch.save(payload, path)
    monkeypatch.setenv("LAB3_HTR_CHECKPOINT", str(path))
    with line_image(12, 20) as image:
        response = submit_image(image)
    assert response.status_code == 503
    assert response.json()["code"] == "model_unavailable"


@pytest.mark.parametrize(("variant", "tau"), [("global", None), ("connection2_tau3", 3)])
def test_m4_joint_checkpoint_loads_both_style_variants(variant, tau, tmp_path) -> None:
    reference = M4Model(tau).eval()
    path = tmp_path / "best.pt"
    torch.save({
        "mode": "train",
        "contract": {
            "stage": "fwa", "variant": "M3+SEN", "style_variant": variant, "style": {"tau": tau},
            "alphabet": ALPHABET, "image_size": list(IMAGE_SIZE),
        },
        "model": reference.state_dict(),
    }, path)
    tensor = torch.rand(1, 1, 40, 97)
    with torch.inference_mode():
        expected = reference(tensor)
    torch.testing.assert_close(NotebookOCR(path).predict_logits(tensor), expected)
