#!/usr/bin/env python3
"""Create reproducible random line and page samples from Bentham R0 archives."""

from __future__ import annotations

import csv
import json
import os
import random
import shutil
import tarfile
import tempfile
from collections import defaultdict
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from xml.etree import ElementTree as ET

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
OUTPUT = ROOT / "data/bentham-sample-30-line-30-page"
SEED = 20261211
LINE_PARTITIONS = {
    "TrainLines.lst": "train",
    "ValidationLines.lst": "validation",
    "TestLines.lst": "test",
}
PAGE_PARTITIONS = {
    "Train.lst": "train",
    "Validation.lst": "validation",
    "Test.lst": "test",
}
GT_ARCHIVE = RAW / "BenthamDatasetR0-GT.tbz"
IMAGE_ARCHIVE = RAW / "BenthamDatasetR0-Images.tbz"


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def relative_member(name: str, expected_root: str) -> PurePosixPath | None:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or not path.parts or path.parts[0] != expected_root:
        raise ValueError(f"Unexpected archive path: {name}")
    relative = PurePosixPath(*path.parts[1:])
    return relative if relative.parts else None


def partition_files() -> tuple[dict[str, str], dict[str, str]]:
    page_split: dict[str, str] = {}
    line_split: dict[str, str] = {}
    wanted = set(PAGE_PARTITIONS) | set(LINE_PARTITIONS)
    found: set[str] = set()
    with tarfile.open(GT_ARCHIVE, mode="r|bz2") as archive:
        for member in archive:
            if member.isdir():
                continue
            relative = relative_member(member.name, "BenthamDatasetR0-GT")
            if relative is None or relative.parts[0] != "Partitions" or relative.name not in wanted:
                continue
            source = archive.extractfile(member)
            if source is None:
                raise OSError(f"Cannot read partition file: {member.name}")
            with source:
                ids = [line.strip() for line in source.read().decode("utf-8-sig").splitlines() if line.strip()]
            if relative.name in PAGE_PARTITIONS:
                split = PAGE_PARTITIONS[relative.name]
                for page_id in ids:
                    if page_id in page_split and page_split[page_id] != split:
                        raise ValueError(f"Page assigned to multiple splits: {page_id}")
                    page_split[page_id] = split
            else:
                split = LINE_PARTITIONS[relative.name]
                for line_id in ids:
                    if line_id in line_split and line_split[line_id] != split:
                        raise ValueError(f"Line assigned to multiple splits: {line_id}")
                    line_split[line_id] = split
            found.add(relative.name)
            if found == wanted:
                break
    if found != wanted:
        raise FileNotFoundError(f"Missing partition files: {sorted(wanted - found)}")
    return page_split, line_split


def by_page(line_split: dict[str, str]) -> dict[str, list[tuple[str, str]]]:
    result: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for line_id, split in line_split.items():
        result[line_id.rsplit("_", 2)[0]].append((line_id, split))
    for items in result.values():
        items.sort(key=lambda item: tuple(int(part) for part in item[0].rsplit("_", 2)[1:]))
    return result


def line_text(line: ET.Element) -> str:
    for node in line.iter():
        if local_name(node.tag) == "Unicode" and node.text and node.text.strip():
            return node.text.strip()
    return ""


def line_points(line: ET.Element) -> list[tuple[int, int]]:
    for node in line:
        if local_name(node.tag) != "Coords":
            continue
        points = [
            (int(point.attrib["x"]), int(point.attrib["y"]))
            for point in node
            if local_name(point.tag) == "Point"
        ]
        if not points and node.attrib.get("points"):
            for value in node.attrib["points"].split():
                x, y = value.split(",", 1)
                points.append((int(x), int(y)))
        return points
    return []


def selected_annotations(
    needed_pages: set[str], selected_lines: set[str], line_ids_by_page: dict[str, list[tuple[str, str]]]
) -> tuple[dict[str, dict], dict[str, dict]]:
    page_records: dict[str, dict] = {}
    line_records: dict[str, dict] = {}
    found: set[str] = set()
    with tarfile.open(GT_ARCHIVE, mode="r|bz2") as archive:
        for member in archive:
            if member.isdir():
                continue
            relative = relative_member(member.name, "BenthamDatasetR0-GT")
            if relative is None or len(relative.parts) != 2 or relative.parts[0] != "PAGE" or relative.suffix.lower() != ".xml":
                continue
            page_id = relative.stem
            if page_id not in needed_pages:
                continue
            source = archive.extractfile(member)
            if source is None:
                raise OSError(f"Cannot read PAGE annotation: {member.name}")
            with source:
                root = ET.fromstring(source.read())
            page = next((element for element in root.iter() if local_name(element.tag) == "Page"), None)
            if page is None:
                raise ValueError(f"PAGE annotation has no Page element: {member.name}")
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
                    f"Line count mismatch for {page_id}: PAGE XML has {len(page_lines)}, "
                    f"partition lists have {len(official_lines)}"
                )

            texts = []
            for (region_index, line_index, line), (line_id, split) in zip(page_lines, official_lines, strict=True):
                text = line_text(line)
                if text:
                    texts.append(text)
                if line_id in selected_lines:
                    points = line_points(line)
                    if len(points) < 3:
                        raise ValueError(f"Selected line has no usable PAGE polygon: {line_id}")
                    line_records[line_id] = {
                        "sample_id": line_id,
                        "sample_type": "line",
                        "page_id": page_id,
                        "split": split,
                        "transcription": text,
                        "transcription_format": "plain_text",
                        "xml_line_id": line.attrib.get("id", ""),
                        "region_index": region_index,
                        "line_index": line_index,
                        "points": points,
                        "bbox_xyxy": json.dumps([
                            min(x for x, _ in points), min(y for _, y in points),
                            max(x for x, _ in points) + 1, max(y for _, y in points) + 1,
                        ]),
                        "annotation_path": f"BenthamDatasetR0-GT/PAGE/{page_id}.xml",
                    }
            if page_id in needed_pages:
                page_records[page_id] = {
                    "sample_id": page_id,
                    "sample_type": "page",
                    "page_id": page_id,
                    "split": "",
                    "transcription": "\n".join(texts),
                    "transcription_format": "plain_text_lines_joined_with_newlines",
                    "annotation_path": f"BenthamDatasetR0-GT/PAGE/{page_id}.xml",
                }
            found.add(page_id)
            if len(found) % 10 == 0:
                print(f"  read {len(found)}/{len(needed_pages)} selected PAGE annotations", flush=True)
            if found == needed_pages:
                break
    if found != needed_pages:
        raise FileNotFoundError(f"Missing PAGE annotations: {sorted(needed_pages - found)}")
    if line_records.keys() != selected_lines:
        raise ValueError(f"Missing selected line labels: {sorted(selected_lines - line_records.keys())}")
    return page_records, line_records


def extract_selected_pages(page_ids: set[str], destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    found: set[str] = set()
    with tarfile.open(IMAGE_ARCHIVE, mode="r|bz2") as archive:
        for member in archive:
            if member.isdir():
                continue
            relative = relative_member(member.name, "BenthamDatasetR0-Images")
            if relative is None or relative.parts[:2] != ("Images", "Pages") or relative.suffix.lower() not in {".jpg", ".jpeg"}:
                continue
            page_id = relative.stem
            if page_id not in page_ids:
                continue
            source = archive.extractfile(member)
            if source is None:
                raise OSError(f"Cannot read page image: {member.name}")
            with source, (destination / f"{page_id}.jpg").open("wb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            found.add(page_id)
            if len(found) % 10 == 0:
                print(f"  extracted {len(found)}/{len(page_ids)} required page images", flush=True)
            if found == page_ids:
                break
    if found != page_ids:
        raise FileNotFoundError(f"Missing page images: {sorted(page_ids - found)}")


def padded_box(points: list[tuple[int, int]], image_size: tuple[int, int]) -> tuple[int, int, int, int]:
    x0 = min(x for x, _ in points)
    y0 = min(y for _, y in points)
    x1 = max(x for x, _ in points) + 1
    y1 = max(y for _, y in points) + 1
    height = max(1, y1 - y0)
    xpad = max(4, round(height * 0.04))
    ypad = max(4, round(height * 0.15))
    return (
        max(0, x0 - xpad), max(0, y0 - ypad),
        min(image_size[0], x1 + xpad), min(image_size[1], y1 + ypad),
    )


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUTPUT}")
    if not GT_ARCHIVE.is_file() or not IMAGE_ARCHIVE.is_file():
        raise FileNotFoundError("Bentham R0 archives are missing from data/raw/")

    page_split, line_split = partition_files()
    if len(page_split) < 30 or len(line_split) < 30:
        raise ValueError("Bentham partitions contain fewer than 30 samples")
    rng = random.Random(SEED)
    selected_pages = rng.sample(sorted(page_split), 30)
    selected_lines = rng.sample(sorted(line_split), 30)
    line_ids_by_page = by_page(line_split)
    line_parent_pages = {line_id.rsplit("_", 2)[0] for line_id in selected_lines}
    needed_pages = line_parent_pages | set(selected_pages)

    print(f"Selected 30 pages and 30 lines with seed {SEED}; extracting annotations and images...", flush=True)
    page_records, line_records = selected_annotations(needed_pages, set(selected_lines), line_ids_by_page)
    for page_id, record in page_records.items():
        record["split"] = page_split[page_id]

    with tempfile.TemporaryDirectory(prefix=".bentham-sample-", dir=ROOT / "data") as temporary:
        work = Path(temporary)
        staging_images = work / "source_pages"
        extract_selected_pages(needed_pages, staging_images)

        output_pages = work / "page_images"
        output_lines = work / "line_images"
        output_pages.mkdir()
        output_lines.mkdir()
        for page_id in selected_pages:
            shutil.copy2(staging_images / f"{page_id}.jpg", output_pages / f"{page_id}.jpg")
            page_records[page_id]["image_path"] = f"page_images/{page_id}.jpg"
        for line_id in selected_lines:
            record = line_records[line_id]
            source_page = staging_images / f"{record['page_id']}.jpg"
            with Image.open(source_page) as opened:
                image = opened.convert("RGB")
                box = padded_box(record["points"], image.size)
                crop_path = output_lines / f"{line_id}.png"
                image.crop(box).convert("L").save(crop_path, compress_level=1)
            record["image_path"] = f"line_images/{line_id}.png"
            record["bbox_xyxy"] = json.dumps([
                min(x for x, _ in record["points"]), min(y for _, y in record["points"]),
                max(x for x, _ in record["points"]) + 1, max(y for _, y in record["points"]) + 1,
            ])
            del record["points"]

        shutil.rmtree(staging_images)

        rows = [line_records[line_id] for line_id in selected_lines] + [page_records[page_id] for page_id in selected_pages]
        fields = [
            "sample_type", "sample_id", "image_path", "page_id", "split", "transcription",
            "transcription_format", "xml_line_id", "region_index", "line_index", "bbox_xyxy", "annotation_path",
        ]
        with (work / "groundtruth.csv").open("w", encoding="utf-8-sig", newline="") as output:
            writer = csv.DictWriter(output, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

        split_counts = {
            sample_type: {
                split: sum(row["sample_type"] == sample_type and row["split"] == split for row in rows)
                for split in ("train", "validation", "test")
            }
            for sample_type in ("line", "page")
        }
        (work / "README.md").write_text(
            "# Bentham R0 random samples\n\n"
            "Contains 30 line crops and 30 full-page images sampled uniformly without replacement from the official Bentham R0 line and page partitions. "
            "`groundtruth.csv` has one row per image and includes its text, sample type, split, and source PAGE annotation. "
            "Page transcriptions join the annotated line texts with newline separators; line transcriptions are copied from their PAGE `Unicode` text.\n\n"
            f"Random seed: `{SEED}`.\n\n"
            f"- Line split counts: {split_counts['line']}\n"
            f"- Page split counts: {split_counts['page']}\n"
            f"- Source archives: `data/raw/BenthamDatasetR0-GT.tbz` and `data/raw/BenthamDatasetR0-Images.tbz` (left unchanged).\n",
            encoding="utf-8",
        )
        os.replace(work, OUTPUT)

    print(f"Created {OUTPUT}: 30 line images, 30 page images, 60 ground-truth rows.")


if __name__ == "__main__":
    main()
