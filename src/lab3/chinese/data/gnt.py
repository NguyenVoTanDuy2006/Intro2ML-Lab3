"""Streaming parser for concatenated CASIA GNT character records."""

from __future__ import annotations

import io
import struct
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Callable, Iterator


class GNTFormatError(ValueError):
    """Raised when a GNT record is truncated or inconsistent."""


@dataclass(frozen=True, slots=True)
class GNTRecord:
    offset: int
    size: int
    raw_code: bytes
    text: str
    width: int
    height: int
    pixels: bytes


@dataclass(frozen=True, slots=True)
class GNTRecordIssue:
    """A complete GNT record that is framed correctly but cannot be used."""

    offset: int
    size: int
    raw_code: bytes
    width: int
    height: int
    reason: str


@dataclass(frozen=True, slots=True)
class GNTMemberIndex:
    member_path: str
    uncompressed_size: int
    compression_type: int


@dataclass(frozen=True, slots=True)
class IndexedGNTRecord:
    member_path: str
    record: GNTRecord


def iter_gnt_records(
    source: BinaryIO | bytes | bytearray | memoryview,
    *,
    on_invalid: Callable[[GNTRecordIssue], None] | None = None,
) -> Iterator[GNTRecord]:
    """Yield validated GNT samples while retaining source offsets and raw labels.

    The four-byte little-endian sample size includes its own size field. Each
    record then stores a two-byte GB code, uint16 width and height, and row-major
    grayscale pixels as specified by CASIA Table 2.
    """
    stream: BinaryIO
    if isinstance(source, (bytes, bytearray, memoryview)):
        stream = io.BytesIO(bytes(source))
    else:
        stream = source

    offset = 0
    while True:
        size_bytes = stream.read(4)
        if size_bytes == b"":
            return
        if len(size_bytes) != 4:
            raise GNTFormatError(f"Truncated sample-size field at byte offset {offset}")

        sample_size = struct.unpack("<I", size_bytes)[0]
        if sample_size < 10:
            raise GNTFormatError(
                f"Invalid sample size {sample_size} at byte offset {offset}; minimum is 10"
            )
        remainder = stream.read(sample_size - 4)
        if len(remainder) != sample_size - 4:
            raise GNTFormatError(
                f"Truncated record at byte offset {offset}: "
                f"expected {sample_size} bytes, received {len(remainder) + 4}"
            )

        raw_code = remainder[:2]
        width, height = struct.unpack_from("<HH", remainder, 2)
        pixels = remainder[6:]
        expected_pixels = width * height
        if len(pixels) != expected_pixels:
            raise GNTFormatError(
                f"Pixel count mismatch at byte offset {offset}: "
                f"header says {width}×{height}, record has {len(pixels)} bytes"
            )
        if width == 0 or height == 0:
            if on_invalid is None:
                raise GNTFormatError(f"Zero-sized image at byte offset {offset}")
            on_invalid(GNTRecordIssue(
                offset=offset,
                size=sample_size,
                raw_code=raw_code,
                width=width,
                height=height,
                reason=f"zero-sized GNT image ({width}x{height})",
            ))
            offset += sample_size
            continue
        try:
            text = _decode_gnt_code(raw_code)
        except UnicodeDecodeError as exc:
            raise GNTFormatError(f"Invalid GBK label at byte offset {offset}: {raw_code!r}") from exc

        yield GNTRecord(
            offset=offset,
            size=sample_size,
            raw_code=raw_code,
            text=text,
            width=width,
            height=height,
            pixels=pixels,
        )
        offset += sample_size


def index_gnt_archive(path: str | Path) -> tuple[GNTMemberIndex, ...]:
    """List GNT members in a ZIP in deterministic order without extracting them."""
    try:
        with zipfile.ZipFile(path, "r") as archive:
            members = [
                GNTMemberIndex(
                    member_path=info.filename,
                    uncompressed_size=info.file_size,
                    compression_type=info.compress_type,
                )
                for info in archive.infolist()
                if not info.is_dir() and info.filename.lower().endswith(".gnt")
            ]
    except (OSError, zipfile.BadZipFile) as exc:
        raise GNTFormatError(f"Cannot read GNT archive {path}: {exc}") from exc
    return tuple(sorted(members, key=lambda member: (member.member_path.casefold(), member.member_path)))


def _decode_gnt_code(raw_code: bytes) -> str:
    """Decode a GBK label, treating zero-padded ASCII as a one-byte code.

    CASIA stores ASCII labels such as ``2`` as ``b"2\\x00"`` in the fixed
    two-byte GNT field. Decoding that pair directly as GBK leaks a NUL into the
    vocabulary and makes the character sample appear to contain two tokens.
    The original two-byte value remains available in ``GNTRecord.raw_code``.
    """
    if len(raw_code) == 2 and raw_code[0] < 0x80 and raw_code[1] == 0:
        raw_code = raw_code[:1]
    return raw_code.decode("gbk", errors="strict")


def iter_gnt_archive_records(path: str | Path) -> Iterator[IndexedGNTRecord]:
    """Stream GNT records from sorted ZIP members with member-local byte offsets."""
    archive_path = Path(path)
    try:
        with zipfile.ZipFile(archive_path, "r") as archive:
            infos = sorted(
                (
                    info
                    for info in archive.infolist()
                    if not info.is_dir() and info.filename.lower().endswith(".gnt")
                ),
                key=lambda info: (info.filename.casefold(), info.filename),
            )
            for info in infos:
                with archive.open(info, "r") as member_stream:
                    try:
                        for record in iter_gnt_records(member_stream):
                            yield IndexedGNTRecord(info.filename, record)
                    except GNTFormatError as exc:
                        raise GNTFormatError(f"Invalid GNT member {info.filename}: {exc}") from exc
    except (OSError, zipfile.BadZipFile) as exc:
        raise GNTFormatError(f"Cannot read GNT archive {archive_path}: {exc}") from exc
