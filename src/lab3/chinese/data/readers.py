"""Bounded CASIA member cache and synchronized frame/feature readers."""

from __future__ import annotations

import hashlib
import io
import os
import zipfile
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path
from collections.abc import Mapping
from typing import Iterable

import numpy as np

from lab3.chinese.data.features import StreamingPCA, batch_directional_features
from lab3.chinese.data.frames import FramePlan, build_frame_plan
from lab3.chinese.data.gnt import GNTFormatError, GNTRecord, iter_gnt_records
from lab3.chinese.data.dgrl import DGRLFormatError, parse_dgrl
from lab3.chinese.data.manifest import Sample


class ReaderError(ValueError):
    """Raised when source records cannot be resolved within reader limits."""


class MemberCache:
    """Disk cache for selected ZIP members with a strict byte ceiling."""

    def __init__(self, root: str | Path, *, max_bytes: int = 256 << 20) -> None:
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes

    def read_member(self, archive_path: str | Path, member_path: str) -> bytes:
        archive = Path(archive_path).resolve()
        try:
            with zipfile.ZipFile(archive, "r") as zipped:
                info = zipped.getinfo(member_path)
                if info.file_size > self.max_bytes:
                    raise ReaderError(
                        f"ZIP member is {info.file_size} bytes, above cache limit {self.max_bytes}; "
                        "use a streaming reader or raise the bounded cache limit"
                    )
                key = f"{archive}:{archive.stat().st_size}:{archive.stat().st_mtime_ns}:{member_path}"
                target = self.root / f"{hashlib.sha256(key.encode()).hexdigest()}.member"
                if target.is_file() and target.stat().st_size == info.file_size:
                    os.utime(target, None)
                    return target.read_bytes()
                with zipped.open(info, "r") as source:
                    payload = source.read(self.max_bytes + 1)
        except (OSError, KeyError, zipfile.BadZipFile) as exc:
            raise ReaderError(f"Cannot read ZIP member {member_path!r} from {archive}: {exc}") from exc
        if len(payload) != info.file_size:
            raise ReaderError(
                f"ZIP member length mismatch for {member_path!r}: "
                f"expected {info.file_size}, received {len(payload)}"
            )
        self._evict_for(len(payload), keep=target)
        temporary = target.with_suffix(".tmp")
        try:
            with temporary.open("wb") as destination:
                destination.write(payload)
                destination.flush()
                os.fsync(destination.fileno())
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
        return payload

    def _evict_for(self, needed: int, *, keep: Path) -> None:
        entries = [path for path in self.root.glob("*.member") if path != keep]
        total = sum(path.stat().st_size for path in entries if path.is_file())
        entries.sort(key=lambda path: (path.stat().st_atime_ns, path.name))
        while total + needed > self.max_bytes and entries:
            candidate = entries.pop(0)
            try:
                size = candidate.stat().st_size
                candidate.unlink()
                total -= size
            except FileNotFoundError:
                continue
        if total + needed > self.max_bytes:
            raise ReaderError("Cannot fit requested ZIP member within the bounded member cache")


class FrameReader:
    """Resolve manifest records and return the shared GMM/CNN frame plan."""

    def __init__(
        self,
        data_root: str | Path,
        samples: Iterable[Sample] | Mapping[str, Sample],
        *,
        cache_root: str | Path,
        member_cache_bytes: int = 256 << 20,
        memory_cache_bytes: int = 128 << 20,
        frame_options: dict[str, int] | None = None,
    ) -> None:
        if memory_cache_bytes < 0:
            raise ValueError("memory_cache_bytes cannot be negative")
        self.data_root = Path(data_root).expanduser().resolve()
        if (self.data_root / "raw").is_dir():
            self.data_root = self.data_root / "raw"
        # Worker readers may share the runner's immutable sample index instead
        # of allocating another multi-million-entry dictionary per worker.
        self.samples = samples if isinstance(samples, Mapping) else {
            sample.sample_id: sample for sample in samples
        }
        self.member_cache = MemberCache(Path(cache_root) / "members", max_bytes=member_cache_bytes)
        self.memory_cache_bytes = memory_cache_bytes
        self.frame_options = dict(frame_options or {})
        self._cache: OrderedDict[str, tuple[FramePlan, int]] = OrderedDict()
        self._cache_bytes = 0

    def read_frames(self, sample_id: str) -> FramePlan:
        if sample_id not in self.samples:
            raise ReaderError(f"Unknown sample_id: {sample_id}")
        sample = self.samples[sample_id]
        if sample_id in self._cache:
            plan, size = self._cache.pop(sample_id)
            self._cache[sample_id] = (plan, size)
            return plan
        if sample.status != "ok":
            raise ReaderError(f"Sample is excluded: {sample_id} ({sample.exclusion_reason or sample.status})")
        if not sample.archive_path:
            raise ReaderError(f"Sample lacks source archive path: {sample_id}")
        archive = self.data_root / sample.archive_path
        try:
            if sample.data_level == "character":
                record = _read_gnt_record(archive, sample.member_path, sample.record_offset, self.member_cache)
                gray = np.frombuffer(record.pixels, dtype=np.uint8).reshape(record.height, record.width)
            elif sample.data_level == "line":
                if archive.suffix.lower() == ".zip":
                    page_payload = self.member_cache.read_member(archive, sample.member_path)
                else:
                    page_payload = archive.read_bytes()
                page = parse_dgrl(page_payload)
                if sample.line_index is None or not 0 <= sample.line_index < len(page.lines):
                    raise ReaderError(f"Invalid DGRL line index for {sample_id}")
                line = page.lines[sample.line_index]
                gray = _line_bitmap(line.pixels, line.width, line.height, line.bits_per_pixel)
            else:
                raise ReaderError(f"Unsupported sample data_level {sample.data_level!r}")
            plan = build_frame_plan(gray, data_level=sample.data_level, **self.frame_options)
        except (OSError, zipfile.BadZipFile, GNTFormatError, DGRLFormatError) as exc:
            raise ReaderError(f"Failed to read frames for {sample_id}: {exc}") from exc
        size = plan.cnn_frames.nbytes + plan.gmm_frames.nbytes
        if self.memory_cache_bytes and size <= self.memory_cache_bytes:
            while self._cache and self._cache_bytes + size > self.memory_cache_bytes:
                _, (_, removed) = self._cache.popitem(last=False)
                self._cache_bytes -= removed
            self._cache[sample_id] = (plan, size)
            self._cache_bytes += size
        return plan


class FeatureReader:
    """Apply train-fitted PCA to the same frame indices used by image models."""

    def __init__(self, frame_reader: FrameReader, pca: StreamingPCA) -> None:
        self.frame_reader = frame_reader
        self.pca = pca

    def read_features(self, sample_id: str) -> tuple[np.ndarray, tuple[int, ...]]:
        plan = self.frame_reader.read_frames(sample_id)
        raw = batch_directional_features(plan.gmm_frames)
        features = self.pca.transform(raw)
        if features.shape[0] != plan.sequence_length:
            raise ReaderError(f"Feature/frame count mismatch for sample {sample_id}")
        return features.astype(np.float32, copy=False), plan.frame_indices


def _read_gnt_record(
    archive_path: Path,
    member_path: str,
    offset: int | None,
    cache: MemberCache,
) -> GNTRecord:
    if offset is None or offset < 0:
        raise ReaderError("GNT record requires a non-negative byte offset")
    try:
        if archive_path.suffix.lower() != ".zip":
            with archive_path.open("rb") as stream:
                stream.seek(offset)
                record = next(iter_gnt_records(stream))
            return replace(record, offset=offset)
        with zipfile.ZipFile(archive_path, "r") as archive:
            info = archive.getinfo(member_path)
            if info.file_size <= cache.max_bytes:
                stream = io.BytesIO(cache.read_member(archive_path, member_path))
            else:
                stream = archive.open(info, "r")
            try:
                stream.seek(offset)
                record = next(iter_gnt_records(stream))
            finally:
                stream.close()
    except (OSError, KeyError, StopIteration, zipfile.BadZipFile, GNTFormatError) as exc:
        raise ReaderError(f"Cannot parse GNT record at offset {offset}: {exc}") from exc
    return replace(record, offset=offset)


def _line_bitmap(pixels: bytes, width: int, height: int, bits_per_pixel: int) -> np.ndarray:
    if bits_per_pixel == 8:
        return np.frombuffer(pixels, dtype=np.uint8).reshape(height, width)
    if bits_per_pixel == 1:
        row_bytes = (width + 7) // 8
        packed = np.frombuffer(pixels, dtype=np.uint8).reshape(height, row_bytes)
        bits = np.unpackbits(packed, axis=1, bitorder="big")[:, :width]
        # R mapping for uncommon 1bpp pages: bit 1 is background, bit 0 ink.
        return np.where(bits != 0, 255, 0).astype(np.uint8)
    raise ReaderError(f"Unsupported DGRL bits_per_pixel: {bits_per_pixel}")
