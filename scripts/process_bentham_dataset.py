#!/usr/bin/env python3
"""Extract Bentham pages and build line crops with official IDs and transcriptions."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from xml.etree import ElementTree as ET

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/bentham"
OUTPUT = DATA / "processed"
RESERVE_BYTES = 5 * 1024**3
PAGE_SPLITS = {
    "Train.lst": "train",
    "Validation.lst": "validation",
    "Test.lst": "test",
}
LINE_SPLITS = {
    "TrainLines.lst": "train",
    "ValidationLines.lst": "validation",
    "TestLines.lst": "test",
}


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def safe_member_path(name: str, archive_root: str) -> PurePosixPath | None:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] != archive_root:
        raise ValueError(f"Unsafe or unexpected archive path: {name}")
    relative = PurePosixPath(*path.parts[1:])
    return relative if relative.parts else None


def copy_member(source: BinaryIO, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("wb") as output:
        shutil.copyfileobj(source, output, length=1024 * 1024)


def extract_source_files(work: Path) -> tuple[int, int]:
    pages_dir = work / "pages"
    annotations_dir = work / "annotations"
    splits_dir = work / "splits"
    page_count = annotation_count = split_count = 0
    archives = (
        (DATA / "BenthamDatasetR0-Images.tbz", "BenthamDatasetR0-Images", "images"),
        (DATA / "BenthamDatasetR0-GT.tbz", "BenthamDatasetR0-GT", "ground_truth"),
    )
    for archive, archive_root, kind in archives:
        if not archive.is_file():
            raise FileNotFoundError(archive)
        print(f"Reading {archive.name}...", flush=True)
        with tarfile.open(archive, mode="r|bz2") as tar:
            for member in tar:
                if member.isdir():
                    continue
                if not member.isfile():
                    raise ValueError(f"Unsupported non-file entry in archive: {member.name}")
                relative = safe_member_path(member.name, archive_root)
                if relative is None:
                    continue
                destination: Path | None = None
                if kind == "images" and relative.parts[:2] == ("Images", "Pages") and relative.suffix.lower() in {".jpg", ".jpeg"}:
                    destination = pages_dir / relative.name
                elif kind == "ground_truth" and relative.parts[0] == "PAGE" and relative.suffix.lower() == ".xml":
                    destination = annotations_dir / relative.name
                elif kind == "ground_truth" and relative.parts[0] == "Partitions" and relative.suffix.lower() == ".lst":
                    destination = splits_dir / relative.name
                if destination is None:
                    continue
                if shutil.disk_usage(DATA).free - member.size < RESERVE_BYTES:
                    raise OSError("Stopping extraction to preserve at least 5 GiB of free disk space")
                source = tar.extractfile(member)
                if source is None:
                    raise OSError(f"Cannot read archive member: {member.name}")
                with source:
                    copy_member(source, destination)
                if kind == "images":
                    page_count += 1
                elif relative.parts[0] == "PAGE":
                    annotation_count += 1
                else:
                    split_count += 1
                if (page_count + annotation_count + split_count) % 500 == 0:
                    print(f"  extracted {page_count:,} pages, {annotation_count:,} PAGE XML, {split_count} split lists", flush=True)
    if page_count == 0 or annotation_count == 0 or split_count == 0:
        raise ValueError("Bentham archives lack the expected page images, PAGE XML, or split files")
    return page_count, annotation_count


def read_page_splits(splits_dir: Path) -> dict[str, str]:
    membership: dict[str, str] = {}
    for filename, split in PAGE_SPLITS.items():
        path = splits_dir / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        for page_id in path.read_text(encoding="utf-8-sig").splitlines():
            page_id = page_id.strip()
            if not page_id:
                continue
            previous = membership.get(page_id)
            if previous and previous != split:
                raise ValueError(f"Bentham page appears in multiple splits: {page_id}")
            membership[page_id] = split
    return membership


def read_line_splits(splits_dir: Path) -> tuple[dict[str, list[tuple[str, str]]], set[str]]:
    by_page: dict[str, list[tuple[str, str]]] = defaultdict(list)
    membership: dict[str, str] = {}
    for filename, split in LINE_SPLITS.items():
        path = splits_dir / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        for sample_id in path.read_text(encoding="utf-8-sig").splitlines():
            sample_id = sample_id.strip()
            if not sample_id:
                continue
            previous = membership.get(sample_id)
            if previous and previous != split:
                raise ValueError(f"Bentham line appears in multiple splits: {sample_id}")
            membership[sample_id] = split
            page_id = sample_id.rsplit("_", 2)[0]
            by_page[page_id].append((sample_id, split))
    for samples in by_page.values():
        samples.sort(key=lambda item: tuple(int(part) for part in item[0].rsplit("_", 2)[1:]))
    return by_page, set(membership)


def line_text(line: ET.Element) -> str:
    for element in line.iter():
        if local_name(element.tag) == "Unicode" and element.text and element.text.strip():
            return element.text.strip()
    return ""


def line_points(line: ET.Element) -> list[tuple[int, int]]:
    for element in line:
        if local_name(element.tag) != "Coords":
            continue
        points = []
        for point in element:
            if local_name(point.tag) == "Point":
                points.append((int(point.attrib["x"]), int(point.attrib["y"])))
        if not points and element.attrib.get("points"):
            for pair in element.attrib["points"].split():
                x, y = pair.split(",", 1)
                points.append((int(x), int(y)))
        return points
    return []


def process_lines(work: Path, page_count: int, annotation_count: int) -> tuple[int, int, int]:
    pages_dir = work / "pages"
    annotations_dir = work / "annotations"
    line_images_dir = work / "line_images"
    new_line_images_dir = work / ".line_images-new"
    old_line_images_dir = work / ".line_images-old"
    if new_line_images_dir.exists() or old_line_images_dir.exists():
        raise FileExistsError("Temporary line image directory already exists; inspect the previous processing attempt")
    new_line_images_dir.mkdir()
    page_splits = read_page_splits(work / "splits")
    line_ids_by_page, all_line_ids = read_line_splits(work / "splits")
    seen_ids: set[str] = set()
    seen_page_ids: set[str] = set()
    rows: list[dict[str, str]] = []
    missing_transcriptions = missing_geometry = 0

    for page_number, annotation_path in enumerate(sorted(annotations_dir.glob("*.xml")), start=1):
        page_id = annotation_path.stem
        seen_page_ids.add(page_id)
        tree = ET.parse(annotation_path)
        page = next((element for element in tree.iter() if local_name(element.tag) == "Page"), None)
        if page is None:
            raise ValueError(f"PAGE XML has no Page element: {annotation_path}")
        image_filename = page.attrib.get("imageFilename", f"{page_id}.jpg")
        page_image_path = pages_dir / Path(image_filename).name
        if not page_image_path.is_file():
            raise FileNotFoundError(f"Missing page image referenced by {annotation_path}: {image_filename}")

        regions = [element for element in page if local_name(element.tag) == "TextRegion"]
        page_lines = [
            (region_index, line_index, line)
            for region_index, region in enumerate(regions, start=1)
            for line_index, line in enumerate(
                [element for element in region if local_name(element.tag) == "TextLine"], start=1
            )
        ]
        official_lines = line_ids_by_page.get(page_id, [])
        if len(page_lines) != len(official_lines):
            raise ValueError(
                f"Bentham line count mismatch for {page_id}: PAGE XML has {len(page_lines)}, "
                f"official split lists have {len(official_lines)}"
            )
        if page_lines and page_splits.get(page_id) != official_lines[0][1]:
            raise ValueError(f"Page and line split assignments disagree for {page_id}")

        with Image.open(page_image_path) as opened:
            page_image = opened.convert("RGB")
            for (region_index, line_index, line), (sample_id, split) in zip(page_lines, official_lines, strict=True):
                if sample_id in seen_ids:
                    raise ValueError(f"Duplicate Bentham line ID: {sample_id}")
                seen_ids.add(sample_id)
                text = line_text(line)
                points = line_points(line)
                if not points:
                    missing_geometry += 1
                    continue

                x0 = min(x for x, _ in points)
                y0 = min(y for _, y in points)
                x1 = max(x for x, _ in points) + 1
                y1 = max(y for _, y in points) + 1
                height = max(1, y1 - y0)
                xpad = max(4, round(height * 0.04))
                ypad = max(4, round(height * 0.15))
                left = max(0, x0 - xpad)
                top = max(0, y0 - ypad)
                right = min(page_image.width, x1 + xpad)
                bottom = min(page_image.height, y1 + ypad)
                if left >= right or top >= bottom:
                    missing_geometry += 1
                    continue

                crop_path = new_line_images_dir / f"{sample_id}.png"
                page_image.crop((left, top, right, bottom)).convert("L").save(crop_path, compress_level=1)
                if not text:
                    missing_transcriptions += 1
                rows.append({
                    "sample_id": sample_id,
                    "sample_type": "line",
                    "page_id": page_id,
                    "xml_line_id": line.attrib.get("id", ""),
                    "region_index": str(region_index),
                    "line_index": str(line_index),
                    "split": split,
                    "image_path": f"line_images/{sample_id}.png",
                    "transcription": text,
                    "transcription_format": "plain_text",
                    "label_status": "labeled" if text else "missing_transcription",
                    "bbox_xyxy": json.dumps([x0, y0, x1, y1]),
                    "annotation_path": f"annotations/{annotation_path.name}",
                    "page_image_path": f"pages/{page_image_path.name}",
                })
        if page_number % 25 == 0:
            print(f"  processed {page_number}/{annotation_count} pages; generated {len(rows):,} line crops", flush=True)

    unmatched_line_ids = len(all_line_ids - seen_ids)
    unmatched_page_ids = len(set(page_splits) - seen_page_ids)
    unassigned_page_ids = len(seen_page_ids - set(page_splits))
    if unmatched_line_ids or unmatched_page_ids or unassigned_page_ids:
        raise ValueError(
            f"Split mapping mismatch: unmatched line IDs={unmatched_line_ids}, "
            f"unmatched pages={unmatched_page_ids}, unassigned pages={unassigned_page_ids}"
        )

    csv_fields = [
        "sample_id", "sample_type", "page_id", "xml_line_id", "region_index", "line_index", "split",
        "image_path", "transcription", "transcription_format", "label_status",
        "bbox_xyxy", "annotation_path", "page_image_path",
    ]
    temporary_csv = work / ".lines.csv-new"
    with temporary_csv.open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows(rows)

    counts = {split: sum(row["split"] == split for row in rows) for split in ("train", "validation", "test", "unassigned")}
    crop_count = sum(bool(row["image_path"]) for row in rows)
    readme = (
        "# Bentham processed line dataset\n\n"
        "This folder contains the extracted Bentham page images, PAGE XML annotations, official split lists, and grayscale line crops. "
        "Each crop uses the bounding box of its PAGE `TextLine` polygon with a small margin.\n\n"
        f"- Page images: {page_count:,}\n"
        f"- PAGE XML files: {annotation_count:,}\n"
        f"- Official line records: {len(rows):,}\n"
        f"- Line crops: {crop_count:,}\n"
        f"- Lines without transcription: {missing_transcriptions:,}\n"
        f"- Lines without usable geometry: {missing_geometry:,}\n"
        f"- Unmatched official line IDs: {unmatched_line_ids:,}\n"
        f"- Unmatched official page IDs: {unmatched_page_ids:,}\n"
        f"- Official line split counts: train {counts['train']:,}, validation {counts['validation']:,}, test {counts['test']:,}; unassigned {counts['unassigned']:,}\n\n"
        "`lines.csv` maps every official line ID to its transcription, PAGE XML line ID, page, split, bounding box, and image. "
        "Official line IDs are matched to PAGE XML lines in document order within each page, after checking the per-page counts. "
        "Page-level and line-level split lists are preserved in `splits/`; transcriptions are plain text from PAGE XML. "
        "The original `.tbz` archives remain alongside this folder.\n"
    )
    temporary_readme = work / ".README.md-new"
    temporary_readme.write_text(readme, encoding="utf-8")

    if old_line_images_dir.exists():
        raise FileExistsError(f"Refusing to overwrite temporary directory: {old_line_images_dir}")
    if line_images_dir.exists():
        os.replace(line_images_dir, old_line_images_dir)
    try:
        os.replace(new_line_images_dir, line_images_dir)
    except Exception:
        if old_line_images_dir.exists():
            os.replace(old_line_images_dir, line_images_dir)
        raise
    if old_line_images_dir.exists():
        shutil.rmtree(old_line_images_dir)
    os.replace(temporary_csv, work / "lines.csv")
    os.replace(temporary_readme, work / "README.md")
    return len(rows), missing_transcriptions, unmatched_line_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refresh", action="store_true", help="Regenerate crops and metadata from extracted files")
    args = parser.parse_args()
    if args.refresh:
        if not OUTPUT.is_dir():
            raise FileNotFoundError(f"Cannot refresh; processed dataset not found: {OUTPUT}")
        page_count = len(list((OUTPUT / "pages").glob("*.jpg")))
        annotation_count = len(list((OUTPUT / "annotations").glob("*.xml")))
        line_count, missing_transcriptions, unmatched_line_ids = process_lines(OUTPUT, page_count, annotation_count)
        print(f"Refreshed {OUTPUT}")
        print(f"Generated {line_count:,} line images; missing transcriptions: {missing_transcriptions:,}; unmatched line IDs: {unmatched_line_ids:,}")
        return
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT}; use --refresh to rebuild crops")
    if shutil.disk_usage(DATA).free < RESERVE_BYTES * 2:
        raise OSError("At least 10 GiB of free disk space is required for safe processing")
    with tempfile.TemporaryDirectory(prefix=".bentham-processed-", dir=DATA) as temporary:
        work = Path(temporary)
        page_count, annotation_count = extract_source_files(work)
        line_count, missing_transcriptions, unmatched_line_ids = process_lines(work, page_count, annotation_count)
        os.replace(work, OUTPUT)
    print(f"Created {OUTPUT}")
    print(f"Generated {line_count:,} line images; missing transcriptions: {missing_transcriptions:,}; unmatched line IDs: {unmatched_line_ids:,}")


if __name__ == "__main__":
    main()
