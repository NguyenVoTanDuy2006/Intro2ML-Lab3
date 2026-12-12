"""Detect handwriting lines with a locally installed Kraken CLI."""

import json
import os
import subprocess
from pathlib import Path
from shutil import which
from tempfile import TemporaryDirectory

from PIL import Image

from .page_layout import Box, PageLayout, orient_page, rectangular_box

PREVIEW_MAX_SIDE = 1800
TIMEOUT_SECONDS = 120


class KrakenLayoutError(RuntimeError):
    def __init__(self, status: int, code: str) -> None:
        super().__init__(code)
        self.status = status
        self.code = code


def kraken_command() -> str | None:
    configured = os.environ.get("LAB3_KRAKEN_COMMAND", "").strip()
    return which(os.path.expanduser(configured) if configured else "kraken")


def detect_kraken_lines(image: Image.Image) -> PageLayout:
    command = kraken_command()
    if not command:
        raise KrakenLayoutError(503, "kraken_unavailable")
    upright, orientation = orient_page(image)
    polygons: list[list[tuple[int, int]]] = []
    boxes: list[Box] = []
    scale = min(1.0, PREVIEW_MAX_SIDE / max(upright.size))
    size = tuple(max(1, round(length * scale)) for length in upright.size)
    sx, sy = upright.width / size[0], upright.height / size[1]
    try:
        with TemporaryDirectory(prefix="lab3-kraken-") as directory:
            source, output = Path(directory) / "page.png", Path(directory) / "lines.json"
            with upright.resize(size, Image.Resampling.LANCZOS) as preview:
                preview.info.pop("exif", None)
                preview.save(source)
            subprocess.run(
                [command, "-d", "cpu", "--threads", "2", "-r", "-i", str(source), str(output), "segment", "-bl"],
                check=True, timeout=TIMEOUT_SECONDS, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            lines = json.loads(output.read_text(encoding="utf-8"))["lines"]
        for line in lines:
            boundary = line.get("boundary")
            if not boundary or len(boundary) < 3:
                continue
            points = [(round(x * sx), round(y * sy)) for x, y in boundary]
            xs, ys = zip(*points, strict=True)
            box = rectangular_box((min(xs), min(ys), max(xs) + 1, max(ys) + 1), upright.size)
            if box is not None:
                boxes.append(box)
                polygons.append(points)
        return PageLayout(upright, orientation, 0, 0, boxes, polygons)
    except subprocess.TimeoutExpired:
        if upright is not image:
            upright.close()
        raise KrakenLayoutError(504, "kraken_timeout") from None
    except (OSError, subprocess.CalledProcessError, ValueError, KeyError, TypeError, AttributeError, OverflowError):
        if upright is not image:
            upright.close()
        raise KrakenLayoutError(502, "kraken_failed") from None
