"""Deterministic metadata, vocabularies, writer maps, and stage splits."""

from __future__ import annotations

import hashlib
import json
import random
import zipfile
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import BinaryIO, Iterable, Iterator, Mapping, Sequence

from lab3.chinese.artifacts import stable_fingerprint
from lab3.chinese.data.dgrl import DGRLFormatError, DGRLLine, parse_dgrl
from lab3.chinese.data.gnt import (
    GNTFormatError,
    GNTRecord,
    GNTRecordIssue,
    iter_gnt_records,
)


UNKNOWN_REFERENCE = "\ufff0"


class ManifestError(ValueError):
    """Raised when dataset inventory or split invariants cannot be satisfied."""


@dataclass(frozen=True, slots=True)
class Sample:
    sample_id: str
    source_dataset: str
    source_partition: str
    member_path: str
    record_offset: int | None
    line_index: int | None
    data_level: str
    transcription: str
    raw_tags: tuple[str, ...]
    canonical_writer_id: str
    writer_id: str
    sen_writer_id: int | None
    width: int
    height: int
    checksum: str = ""
    archive_path: str = ""
    source_format: str = ""
    status: str = "ok"
    exclusion_reason: str | None = None


@dataclass(frozen=True, slots=True)
class Vocabulary:
    classes: tuple[str, ...]
    class_to_id: dict[str, int]
    raw_codes_by_class: dict[str, tuple[str, ...]]
    fingerprint: str


@dataclass(frozen=True, slots=True)
class StageManifest:
    stage: str
    scope: str
    split_role: str
    sample_ids: tuple[str, ...]
    manifest_hash: str
    source_manifest_hash: str
    seed: int
    counts: dict[str, int]
    exclusions: dict[str, int]


@dataclass(frozen=True, slots=True)
class SourceArchive:
    relative_path: str
    source_dataset: str
    source_partition: str
    format: str
    size_bytes: int
    sha256: str | None
    member_count: int
    uncompressed_bytes: int


@dataclass(frozen=True, slots=True)
class ManifestBundle:
    samples: tuple[Sample, ...]
    vocabulary: Vocabulary
    sen_writer_map: dict[str, int]
    stage_manifests: tuple[StageManifest, ...]
    source_manifest_hash: str
    pilot_dev_writers: tuple[str, ...]


def build_vocabulary(samples_or_labels: Iterable[Sample | str]) -> Vocabulary:
    """Build a stable lexical vocabulary, preserving observed raw GNT codes."""
    labels: set[str] = set()
    raw_by_label: dict[str, set[str]] = {}
    for item in samples_or_labels:
        if isinstance(item, Sample):
            if item.data_level != "character" or item.status != "ok":
                continue
            label = item.transcription
            if label:
                labels.add(label)
                raw_by_label.setdefault(label, set()).update(item.raw_tags)
        else:
            label = str(item)
            if label:
                labels.add(label)
    classes = tuple(sorted(labels, key=lambda value: tuple(ord(char) for char in value)))
    class_to_id = {label: index for index, label in enumerate(classes)}
    raw_codes = {label: tuple(sorted(raw_by_label.get(label, ()))) for label in classes}
    fingerprint = stable_fingerprint({"classes": classes, "raw_codes_by_class": raw_codes})
    return Vocabulary(classes, class_to_id, raw_codes, fingerprint)


def derive_sen_writer_map(samples: Iterable[Sample]) -> dict[str, int]:
    """Assign contiguous IDs to canonical-writer/data-level pairs.

    Character and line observations intentionally receive distinct SEN classes,
    matching the paper's separate pools. Source-local writer IDs are namespaced
    by dataset during inventory because CASIA reuses numeric IDs across releases.
    """
    keys = sorted({
        f"{sample.canonical_writer_id}|{sample.data_level}"
        for sample in samples
        if sample.status == "ok" and sample.data_level in {"character", "line"}
    })
    return {key: index for index, key in enumerate(keys)}


def manifest_fingerprint(samples: Iterable[Sample]) -> str:
    """Hash full sample metadata independent of input iteration order."""
    rows = [asdict(sample) for sample in samples]
    rows.sort(key=lambda row: row["sample_id"])
    return stable_fingerprint(rows)


def create_stage_manifests(
    samples: Sequence[Sample],
    *,
    mode: str,
    seed: int = 42,
    ocr_dev_fraction: float = 0.05,
    sen_dev_fraction: float = 0.05,
    sen_dev_count: int = 132_197,
    scope: str = "core",
) -> ManifestBundle:
    """Create immutable M0/M1/M2/SEN/FAST manifests from an inventory.

    In pilot mode, complete canonical writers are held out for OCR validation;
    SEN development is then sampled from remaining writers while retaining at
    least one training image for every SEN writer class. Full mode keeps all OCR
    data for training and makes the published-size SEN image holdout where
    possible.
    """
    if mode not in {"pilot", "full", "smoke", "preflight"}:
        raise ManifestError(f"Unsupported manifest mode: {mode!r}")
    if not 0.0 <= ocr_dev_fraction < 1.0 or not 0.0 <= sen_dev_fraction < 1.0:
        raise ManifestError("Development fractions must be in [0, 1)")
    if sen_dev_count < 0:
        raise ManifestError("sen_dev_count cannot be negative")

    good = [sample for sample in samples if sample.status == "ok"]
    if len({sample.sample_id for sample in good}) != len(good):
        raise ManifestError("sample_id values must be unique")
    writer_map = derive_sen_writer_map(good)
    normalized = tuple(
        replace(sample, sen_writer_id=writer_map[f"{sample.canonical_writer_id}|{sample.data_level}"])
        if sample.status == "ok" and sample.data_level in {"character", "line"}
        else sample
        for sample in samples
    )
    source_hash = manifest_fingerprint(normalized)

    line_writers = sorted({
        sample.canonical_writer_id
        for sample in normalized
        if sample.status == "ok" and sample.data_level == "line"
    })
    dev_writers: tuple[str, ...] = ()
    if mode == "pilot" and line_writers and ocr_dev_fraction > 0:
        if len(line_writers) < 2:
            raise ManifestError("Pilot OCR split needs at least two line writers")
        desired = min(len(line_writers) - 1, max(1, round(len(line_writers) * ocr_dev_fraction)))
        shuffled = line_writers.copy()
        random.Random(seed).shuffle(shuffled)
        dev_writers = tuple(sorted(shuffled[:desired]))
    dev_writer_set = set(dev_writers)

    eligible = [sample for sample in normalized if sample.status == "ok"]
    ocr_dev_lines = [
        sample for sample in eligible
        if sample.data_level == "line" and sample.canonical_writer_id in dev_writer_set
    ]
    ocr_train = [sample for sample in eligible if sample.canonical_writer_id not in dev_writer_set]
    sen_dev = _choose_sen_dev(
        ocr_train,
        seed=seed,
        fraction=sen_dev_fraction if mode != "full" else 0.0,
        count=sen_dev_count if mode == "full" else None,
    )
    sen_dev_ids = {sample.sample_id for sample in sen_dev}
    sen_train = [sample for sample in ocr_train if sample.sample_id not in sen_dev_ids]
    line_train = [sample for sample in ocr_train if sample.data_level == "line"]

    manifests = (
        _stage("m0_train", scope, "train", ocr_train, source_hash, seed),
        _stage("m1_train", scope, "train", ocr_train, source_hash, seed),
        _stage("m2_train", scope, "train", line_train, source_hash, seed),
        _stage("fast_train", scope, "train", line_train, source_hash, seed),
        _stage("ocr_dev", scope, "dev", ocr_dev_lines, source_hash, seed),
        _stage("sen_train", scope, "train", sen_train, source_hash, seed),
        _stage("sen_dev", scope, "dev", sen_dev, source_hash, seed),
    )
    return ManifestBundle(
        samples=normalized,
        vocabulary=build_vocabulary(normalized),
        sen_writer_map=writer_map,
        stage_manifests=manifests,
        source_manifest_hash=source_hash,
        pilot_dev_writers=dev_writers,
    )


def _choose_sen_dev(
    samples: Sequence[Sample],
    *,
    seed: int,
    fraction: float,
    count: int | None,
) -> list[Sample]:
    by_writer: dict[int, list[Sample]] = {}
    for sample in samples:
        if sample.sen_writer_id is not None:
            by_writer.setdefault(sample.sen_writer_id, []).append(sample)
    target = round(len(samples) * fraction) if count is None else min(count, max(0, len(samples) - len(by_writer)))
    if target <= 0:
        return []
    candidates = list(samples)
    random.Random(seed + 1).shuffle(candidates)
    remaining = {writer_id: len(writer_samples) for writer_id, writer_samples in by_writer.items()}
    selected: list[Sample] = []
    for sample in candidates:
        if len(selected) >= target:
            break
        writer_id = sample.sen_writer_id
        if writer_id is None or remaining.get(writer_id, 0) <= 1:
            continue
        selected.append(sample)
        remaining[writer_id] -= 1
    return selected


def _stage(
    stage: str,
    scope: str,
    split_role: str,
    samples: Sequence[Sample],
    source_hash: str,
    seed: int,
) -> StageManifest:
    sample_ids = tuple(sorted(sample.sample_id for sample in samples))
    counts: dict[str, int] = {}
    exclusions: dict[str, int] = {}
    for sample in samples:
        counts[sample.data_level] = counts.get(sample.data_level, 0) + 1
        if sample.exclusion_reason:
            exclusions[sample.exclusion_reason] = exclusions.get(sample.exclusion_reason, 0) + 1
    body = {
        "stage": stage,
        "scope": scope,
        "split_role": split_role,
        "sample_ids": sample_ids,
        "source_manifest_hash": source_hash,
        "seed": seed,
        "counts": counts,
        "exclusions": exclusions,
    }
    return StageManifest(**body, manifest_hash=stable_fingerprint(body))


def sha256_file(path: str | Path, *, chunk_size: int = 1 << 20) -> str:
    """Hash a potentially large source archive without loading it into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while block := source.read(chunk_size):
            digest.update(block)
    return digest.hexdigest()


def inventory_source_archives(
    data_root: str | Path,
    *,
    max_archives: int | None = None,
    hash_archives: bool = True,
) -> tuple[SourceArchive, ...]:
    """Inventory ZIP archives and already-extracted GNT/DGRL source files."""
    root = Path(data_root).expanduser().resolve()
    if (root / "raw").is_dir():
        root = root / "raw"
    archives: list[SourceArchive] = []
    if max_archives is not None and max_archives < 1:
        raise ManifestError("max_archives must be positive or None")
    paths = sorted(
        (path for path in root.rglob("*")
         if path.is_file() and path.suffix.lower() in {".zip", ".gnt", ".dgrl"}),
        key=lambda path: (path.as_posix().casefold(), path.as_posix()),
    )
    if max_archives is not None:
        paths = paths[:max_archives]
    for path in paths:
        relative = path.relative_to(root).as_posix()
        parts = Path(relative).parts
        dataset = next(
            (part for part in parts if part.upper().startswith(("HWDB", "ICDAR"))),
            "unknown",
        )
        lower_parts = {part.lower() for part in parts}
        partition = "test" if "test" in lower_parts else "train" if "train" in lower_parts else "unspecified"
        if path.suffix.lower() == ".zip":
            try:
                with zipfile.ZipFile(path, "r") as archive:
                    members = [info for info in archive.infolist() if not info.is_dir()]
                    uncompressed_bytes = sum(info.file_size for info in members)
                    member_count = len(members)
            except (OSError, zipfile.BadZipFile) as exc:
                raise ManifestError(f"Cannot inventory source archive {path}: {exc}") from exc
            source_format = "zip"
        else:
            uncompressed_bytes = path.stat().st_size
            member_count = 1
            source_format = path.suffix[1:].upper()
        archives.append(SourceArchive(
            relative_path=relative,
            source_dataset=dataset,
            source_partition=partition,
            format=source_format,
            size_bytes=path.stat().st_size,
            sha256=sha256_file(path) if hash_archives else None,
            member_count=member_count,
            uncompressed_bytes=uncompressed_bytes,
        ))
    if not archives:
        raise ManifestError(f"No ZIP, GNT, or DGRL source files found under {root}")
    return tuple(archives)


def iter_dataset_samples(
    data_root: str | Path,
    *,
    max_samples: int | None = None,
    sample_caps: Mapping[str, int] | None = None,
) -> Iterator[Sample]:
    """Stream sample metadata from zipped or extracted CASIA GNT/DGRL sources.

    HWDB1.x source train and test partitions are both part of the recognition
    training pool; HWDB2.x uses train only. ICDAR and unsupported partitions are
    deliberately not parsed here and can never enter a fitting manifest.
    """
    root = Path(data_root).expanduser().resolve()
    if (root / "raw").is_dir():
        root = root / "raw"
    produced = 0
    counts = {"character": 0, "line": 0}
    if max_samples is not None and max_samples < 0:
        raise ManifestError("max_samples must be non-negative or None")
    caps = dict(sample_caps or {})
    if any(level not in counts or value < 0 for level, value in caps.items()):
        raise ManifestError("sample_caps must map character/line to non-negative counts")
    source_paths = sorted(
        (path for path in root.rglob("*")
         if path.is_file() and path.suffix.lower() in {".zip", ".gnt", ".dgrl"}),
        key=lambda path: (path.as_posix().casefold(), path.as_posix()),
    )
    for source_path in source_paths:
        parts = source_path.relative_to(root).parts
        source_key = source_path.relative_to(root).as_posix()
        dataset = next((part for part in parts if part.upper().startswith("HWDB")), None)
        lower_parts = {part.lower() for part in parts}
        if dataset is None or dataset.upper().startswith("HWDB2.") and "test" in lower_parts:
            continue
        partition = "test" if "test" in lower_parts else "train" if "train" in lower_parts else "unspecified"
        source_suffix = source_path.suffix.lower()
        if dataset.upper().startswith("HWDB1.") and partition not in {"train", "test"}:
            continue
        if dataset.upper().startswith("HWDB2.") and partition != "train":
            continue
        try:
            if source_suffix == ".zip":
                with zipfile.ZipFile(source_path, "r") as archive:
                    members = sorted(
                        (info for info in archive.infolist() if not info.is_dir()),
                        key=lambda info: (info.filename.casefold(), info.filename),
                    )
                    for info in members:
                        suffix = Path(info.filename).suffix.lower()
                        writer_id = Path(info.filename).stem.split("-", 1)[0]
                        canonical_writer = f"{dataset}:{writer_id}"
                        if dataset.upper().startswith("HWDB1.") and suffix == ".gnt":
                            if counts["character"] >= caps.get("character", float("inf")):
                                continue
                            with archive.open(info, "r") as stream:
                                for record in _iter_gnt_records_with_issues(stream):
                                    if counts["character"] >= caps.get("character", float("inf")):
                                        break
                                    if max_samples is not None and produced >= max_samples:
                                        return
                                    sample_id = f"{source_key}::{info.filename}@{record.offset:012d}"
                                    if isinstance(record, GNTRecordIssue):
                                        yield _excluded_character_sample(
                                            sample_id, dataset, partition, info.filename,
                                            source_key, writer_id, record,
                                        )
                                        continue
                                    yield _character_sample(sample_id, dataset, partition,
                                                            info.filename, source_key, writer_id, record)
                                    produced += 1
                                    counts["character"] += 1
                        elif dataset.upper().startswith("HWDB2.") and suffix == ".dgrl":
                            if counts["line"] >= caps.get("line", float("inf")):
                                continue
                            try:
                                page = parse_dgrl(archive.read(info))
                            except DGRLFormatError as exc:
                                raise ManifestError(f"Invalid DGRL member {info.filename}: {exc}") from exc
                            for line in page.lines:
                                if counts["line"] >= caps.get("line", float("inf")):
                                    break
                                if max_samples is not None and produced >= max_samples:
                                    return
                                sample_id = f"{source_key}::{info.filename}#{line.line_index}"
                                yield _line_sample(
                                    sample_id, dataset, partition, info.filename,
                                    source_key, writer_id, page.format_code, line,
                                )
                                produced += 1
                                counts["line"] += 1
            elif dataset.upper().startswith("HWDB1.") and source_suffix == ".gnt":
                if counts["character"] >= caps.get("character", float("inf")):
                    continue
                writer_id = source_path.stem.split("-", 1)[0]
                canonical_writer = f"{dataset}:{writer_id}"
                with source_path.open("rb") as stream:
                    for record in _iter_gnt_records_with_issues(stream):
                        if counts["character"] >= caps.get("character", float("inf")):
                            break
                        if max_samples is not None and produced >= max_samples:
                            return
                        sample_id = f"{source_key}@{record.offset:012d}"
                        if isinstance(record, GNTRecordIssue):
                            yield _excluded_character_sample(
                                sample_id, dataset, partition, "", source_key,
                                writer_id, record,
                            )
                            continue
                        yield _character_sample(
                            sample_id, dataset, partition, "", source_key,
                            writer_id, record,
                        )
                        produced += 1
                        counts["character"] += 1
            elif dataset.upper().startswith("HWDB2.") and source_suffix == ".dgrl":
                if counts["line"] >= caps.get("line", float("inf")):
                    continue
                writer_id = source_path.stem.split("-", 1)[0]
                canonical_writer = f"{dataset}:{writer_id}"
                try:
                    page = parse_dgrl(source_path.read_bytes())
                except DGRLFormatError as exc:
                    raise ManifestError(f"Invalid DGRL source file {source_path}: {exc}") from exc
                for line in page.lines:
                    if counts["line"] >= caps.get("line", float("inf")):
                        break
                    if max_samples is not None and produced >= max_samples:
                        return
                    sample_id = f"{source_key}#{line.line_index}"
                    yield _line_sample(
                        sample_id, dataset, partition, "", source_key,
                        writer_id, page.format_code, line,
                    )
                    produced += 1
                    counts["line"] += 1
        except (OSError, zipfile.BadZipFile, GNTFormatError) as exc:
            raise ManifestError(f"Cannot inventory source {source_path}: {exc}") from exc


def _iter_gnt_records_with_issues(
    stream: BinaryIO,
) -> Iterator[GNTRecord | GNTRecordIssue]:
    """Yield usable records and well-framed invalid records in source order."""
    issues: list[GNTRecordIssue] = []
    for record in iter_gnt_records(stream, on_invalid=issues.append):
        while issues and issues[0].offset < record.offset:
            yield issues.pop(0)
        yield record
    yield from issues


def _character_sample(
    sample_id: str,
    dataset: str,
    partition: str,
    member_path: str,
    source_path: str,
    writer_id: str,
    record: GNTRecord,
) -> Sample:
    canonical_writer = f"{dataset}:{writer_id}"
    return Sample(
        sample_id=sample_id,
        source_dataset=dataset,
        source_partition=partition,
        member_path=member_path,
        record_offset=record.offset,
        line_index=None,
        data_level="character",
        transcription=record.text,
        raw_tags=(record.raw_code.hex(),),
        canonical_writer_id=canonical_writer,
        writer_id=writer_id,
        sen_writer_id=None,
        width=record.width,
        height=record.height,
        checksum=hashlib.sha256(record.pixels).hexdigest(),
        archive_path=source_path,
        source_format="GNT",
    )


def _excluded_character_sample(
    sample_id: str,
    dataset: str,
    partition: str,
    member_path: str,
    source_path: str,
    writer_id: str,
    issue: GNTRecordIssue,
) -> Sample:
    return Sample(
        sample_id=sample_id,
        source_dataset=dataset,
        source_partition=partition,
        member_path=member_path,
        record_offset=issue.offset,
        line_index=None,
        data_level="character",
        transcription="",
        raw_tags=(issue.raw_code.hex(),),
        canonical_writer_id=f"{dataset}:{writer_id}",
        writer_id=writer_id,
        sen_writer_id=None,
        width=issue.width,
        height=issue.height,
        archive_path=source_path,
        source_format="GNT",
        status="excluded",
        exclusion_reason=issue.reason,
    )


def _line_sample(
    sample_id: str,
    dataset: str,
    partition: str,
    member_path: str,
    source_path: str,
    writer_id: str,
    page_format: str,
    line: DGRLLine,
) -> Sample:
    transcription = "".join(
        token if token is not None else UNKNOWN_REFERENCE
        for token in line.decoded_tags
    )
    return Sample(
        sample_id=sample_id,
        source_dataset=dataset,
        source_partition=partition,
        member_path=member_path,
        record_offset=None,
        line_index=line.line_index,
        data_level="line",
        transcription=transcription,
        raw_tags=tuple(tag.hex() for tag in line.raw_tags),
        canonical_writer_id=f"{dataset}:{writer_id}",
        writer_id=writer_id,
        sen_writer_id=None,
        width=line.width,
        height=line.height,
        checksum=hashlib.sha256(line.pixels).hexdigest(),
        archive_path=source_path,
        source_format=page_format,
    )


def write_jsonl_manifest(samples: Iterable[Sample], path: str | Path) -> tuple[int, str]:
    """Stream normalized sample records to JSONL and return count plus digest."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    count = 0
    temporary = output.with_name(f".{output.name}.tmp")
    try:
        with temporary.open("wb") as destination:
            for sample in samples:
                line = (json.dumps(asdict(sample), ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
                destination.write(line)
                digest.update(line)
                count += 1
            destination.flush()
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    return count, digest.hexdigest()
