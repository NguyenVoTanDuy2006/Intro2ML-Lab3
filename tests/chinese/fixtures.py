"""Small deterministic records shared by parser and HMM tests."""

from __future__ import annotations

import struct
from typing import Any


def gnt_record(
    code: bytes = b"\xb0\xa1",
    *,
    width: int = 2,
    height: int = 2,
    pixels: bytes = b"\x00\x40\x80\xff",
) -> bytes:
    """Build one size-prefixed CASIA GNT character record."""
    if len(code) != 2:
        raise ValueError("GNT labels must contain exactly two bytes")
    if width <= 0 or height <= 0 or len(pixels) != width * height:
        raise ValueError("pixel payload length must equal width × height")
    record_size = 10 + len(pixels)
    return struct.pack("<I", record_size) + code + struct.pack("<HH", width, height) + pixels


def gnt_member(*records: bytes) -> bytes:
    """Join GNT records into a synthetic member byte stream."""
    return b"".join(records)


def dgrl_page(
    lines: list[dict[str, Any]],
    *,
    page_width: int = 40,
    page_height: int = 20,
    code_type: bytes = b"GB",
    code_length: int = 2,
    bits_per_pixel: int = 8,
    format_code: bytes = b"DGRL",
    illustration: bytes = b"#synthetic\x00",
) -> bytes:
    """Build a one-page DGRL stream using CASIA's documented little-endian records."""
    header_size = 36 + len(illustration)
    header = (
        struct.pack("<I", header_size)
        + format_code.ljust(8, b"\x00")
        + illustration
        + code_type.ljust(20, b"\x00")
        + struct.pack("<HH", code_length, bits_per_pixel)
    )
    if len(header) != header_size:
        raise ValueError("DGRL illustration/header size is inconsistent")

    chunks = [header, struct.pack("<iii", page_height, page_width, len(lines))]
    for line in lines:
        tags = line["tags"]
        if any(len(tag) != code_length for tag in tags):
            raise ValueError("each DGRL tag must match code_length")
        width = line["width"]
        height = line["height"]
        expected_pixels = height * (width if bits_per_pixel == 8 else (width + 7) // 8)
        pixels = line["pixels"]
        if len(pixels) != expected_pixels:
            raise ValueError("DGRL bitmap payload has the wrong length")
        chunks.append(struct.pack("<i", len(tags)))
        chunks.extend(tags)
        chunks.append(
            struct.pack(
                "<iiii",
                line["top"],
                line["left"],
                height,
                width,
            )
        )
        chunks.append(pixels)
    return b"".join(chunks)


def known_hmm_fixture() -> dict[str, Any]:
    """Return a hand-checkable two-state sequence with known state labels."""
    return {
        "emissions": [[0.9, 0.1], [0.8, 0.2], [0.1, 0.9], [0.2, 0.8]],
        "transitions": [[0.8, 0.2], [0.0, 1.0]],
        "initial": [1.0, 0.0],
        "state_path": [0, 0, 1, 1],
    }
