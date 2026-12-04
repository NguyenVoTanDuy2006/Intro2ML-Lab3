"""Streaming parser for CASIA DGRL annotated page records."""

from __future__ import annotations

import io
import struct
from dataclasses import dataclass
from typing import BinaryIO


class DGRLFormatError(ValueError):
    """Raised when a DGRL header, line, tag, or bitmap is malformed."""


@dataclass(frozen=True, slots=True)
class DGRLLine:
    line_index: int
    raw_tags: tuple[bytes, ...]
    decoded_tags: tuple[str | None, ...]
    raw_garbage: tuple[bool, ...]
    top: int
    left: int
    height: int
    width: int
    pixels: bytes
    bits_per_pixel: int


@dataclass(frozen=True, slots=True)
class DGRLPage:
    format_code: str
    width: int
    height: int
    code_type: str
    code_length: int
    bits_per_pixel: int
    illustration: bytes
    lines: tuple[DGRLLine, ...]


def parse_dgrl(source: BinaryIO | bytes | bytearray | memoryview) -> DGRLPage:
    """Parse one CASIA page, retaining raw tags and line bitmaps.

    The parser follows the official DGRL Table 4 layout: a variable-length
    header, page dimensions/count, and concatenated line records. Numeric
    fields are little-endian as stored in the CASIA files.
    """
    reader = _Reader(source)
    header_size = reader.uint32("header size")
    if header_size < 36:
        raise DGRLFormatError(f"DGRL header size must be at least 36 bytes, got {header_size}")

    format_code = reader.read_exact(8, "format code")
    normalized_format_code = format_code.rstrip(b"\x00 ")
    if normalized_format_code not in {b"DGRL", b"DGR"}:
        raise DGRLFormatError(f"Invalid DGRL format code: {format_code!r}")

    illustration_size = header_size - 36
    illustration = reader.read_exact(illustration_size, "illustration")
    code_type_bytes = reader.read_exact(20, "code type")
    try:
        code_type = code_type_bytes.rstrip(b"\x00 ").decode("ascii", errors="strict")
    except UnicodeDecodeError as exc:
        raise DGRLFormatError("DGRL code type must be ASCII") from exc
    code_length = reader.uint16("code length")
    bits_per_pixel = reader.uint16("bits per pixel")
    if code_length not in {1, 2, 4}:
        raise DGRLFormatError(f"Unsupported DGRL code length: {code_length}")
    if bits_per_pixel not in {1, 8}:
        raise DGRLFormatError(f"Unsupported DGRL bits per pixel: {bits_per_pixel}")
    decoder = _codec_for(code_type)

    height = reader.int32("page height")
    width = reader.int32("page width")
    line_count = reader.int32("line count")
    if height <= 0 or width <= 0:
        raise DGRLFormatError(f"Invalid page dimensions: {width}×{height}")
    if line_count < 0:
        raise DGRLFormatError(f"Invalid line count: {line_count}")

    lines: list[DGRLLine] = []
    for line_index in range(line_count):
        char_count = reader.int32(f"line {line_index} character count")
        if char_count < 0:
            raise DGRLFormatError(f"Negative character count on line {line_index}")
        tags_blob = reader.read_exact(
            code_length * char_count,
            f"line {line_index} character tags",
        )
        raw_tags = tuple(
            tags_blob[index * code_length : (index + 1) * code_length]
            for index in range(char_count)
        )
        top = reader.int32(f"line {line_index} top")
        left = reader.int32(f"line {line_index} left")
        line_height = reader.int32(f"line {line_index} height")
        line_width = reader.int32(f"line {line_index} width")
        if line_height <= 0 or line_width <= 0:
            raise DGRLFormatError(
                f"Invalid line {line_index} dimensions: {line_width}×{line_height}"
            )

        row_bytes = line_width if bits_per_pixel == 8 else (line_width + 7) // 8
        pixels = reader.read_exact(
            line_height * row_bytes,
            f"line {line_index} bitmap",
        )
        garbage = tuple(all(byte == 0xFF for byte in tag) for tag in raw_tags)
        decoded: list[str | None] = []
        for tag, is_garbage in zip(raw_tags, garbage, strict=True):
            if is_garbage:
                decoded.append(None)
                continue
            try:
                decoded.append(_decode_tag(tag, decoder))
            except UnicodeDecodeError as exc:
                raise DGRLFormatError(
                    f"Invalid {code_type} tag {tag!r} on line {line_index}"
                ) from exc

        lines.append(
            DGRLLine(
                line_index=line_index,
                raw_tags=raw_tags,
                decoded_tags=tuple(decoded),
                raw_garbage=garbage,
                top=top,
                left=left,
                height=line_height,
                width=line_width,
                pixels=pixels,
                bits_per_pixel=bits_per_pixel,
            )
        )

    if reader.read_optional_byte():
        raise DGRLFormatError("Unexpected trailing bytes after DGRL page records")
    return DGRLPage(
        format_code=normalized_format_code.decode("ascii"),
        width=width,
        height=height,
        code_type=code_type,
        code_length=code_length,
        bits_per_pixel=bits_per_pixel,
        illustration=illustration,
        lines=tuple(lines),
    )


class _Reader:
    def __init__(self, source: BinaryIO | bytes | bytearray | memoryview) -> None:
        if isinstance(source, (bytes, bytearray, memoryview)):
            self._stream: BinaryIO = io.BytesIO(bytes(source))
        else:
            self._stream = source
        self.offset = 0

    def read_exact(self, count: int, field: str) -> bytes:
        if count < 0:
            raise DGRLFormatError(f"Negative byte count while reading {field}")
        value = self._stream.read(count)
        self.offset += len(value)
        if len(value) != count:
            raise DGRLFormatError(
                f"Truncated DGRL {field} at byte offset {self.offset - len(value)}: "
                f"expected {count} bytes, received {len(value)}"
            )
        return value

    def uint16(self, field: str) -> int:
        return struct.unpack("<H", self.read_exact(2, field))[0]

    def uint32(self, field: str) -> int:
        return struct.unpack("<I", self.read_exact(4, field))[0]

    def int32(self, field: str) -> int:
        return struct.unpack("<i", self.read_exact(4, field))[0]

    def read_optional_byte(self) -> bytes:
        value = self._stream.read(1)
        self.offset += len(value)
        return value


def _codec_for(code_type: str) -> str:
    normalized = code_type.strip().upper().replace("_", "-")
    if normalized in {"GB", "GBK", "GB2312"}:
        return "gbk"
    if normalized == "ASCII":
        return "ascii"
    if normalized in {"UTF8", "UTF-8"}:
        return "utf-8"
    raise DGRLFormatError(f"Unsupported DGRL code type: {code_type!r}")


def _decode_tag(tag: bytes, decoder: str) -> str:
    """Decode fixed-width tags, trimming CASIA's zero-padded ASCII codes."""
    if decoder == "gbk" and len(tag) == 2 and tag[0] < 0x80 and tag[1] == 0:
        tag = tag[:1]
    return tag.decode(decoder, errors="strict")
