#!/usr/bin/env python3
"""Build the unified sample manifest from the extracted source datasets."""

from __future__ import annotations

import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parent
LABEL = "tập gốc"
FIELDS = [
    "dataset_label",
    "source_id",
    "source_subset",
    "official_split",
    "sample_type",
    "sample_id",
    "parent_id",
    "writer_id",
    "image_path",
    "transcription",
    "transcription_format",
    "label_status",
    "annotation_path",
    "fold_splits",
]


def rel(path: Path | None) -> str:
    return path.relative_to(ROOT).as_posix() if path else ""


def local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def parse_cvl_annotation(path: Path) -> dict[str, list[str]]:
    # CVL XML files declare UTF-16 but contain single-byte Western text.
    content = path.read_bytes().decode("cp1252")
    content = re.sub(r"^\s*<\?xml[^?]*\?>\s*", "", content, count=1)
    root = ET.fromstring(content)
    page = next(element for element in root.iter() if local_name(element.tag) == "Page")
    regions = next(element for element in page if local_name(element.tag) == "AttrRegion")
    line_texts: dict[str, list[str]] = defaultdict(list)
    for region in regions.iter():
        if local_name(region.tag) != "AttrRegion" or region.attrib.get("attrType") != "2":
            continue
        words = [
            child.attrib["text"]
            for child in region.iter()
            if local_name(child.tag) == "AttrRegion"
            and child.attrib.get("attrType") == "1"
            and "text" in child.attrib
        ]
        if words and region.attrib.get("id"):
            line_texts[region.attrib["id"]].append(" ".join(words))
    return line_texts


def add_row(rows: list[dict[str, str]], **values: str) -> None:
    row = {field: "" for field in FIELDS}
    row.update(dataset_label=LABEL, **values)
    rows.append(row)


def build_rows() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    page_splits: dict[str, str] = {}
    annotation_by_page: dict[str, str] = {}
    line_text_by_page: dict[str, dict[str, list[str]]] = {}

    for subset in ("trainset", "testset"):
        split = "train" if subset == "trainset" else "test"
        page_dir = ROOT / "sources/cvl" / subset / "pages"
        xml_dir = ROOT / "sources/cvl" / subset / "xml"
        page_ids = {path.stem for path in page_dir.glob("*.tif")}
        page_splits.update({page_id: split for page_id in page_ids})
        for page_id in sorted(page_ids):
            xml_path = xml_dir / f"{page_id}_attributes.xml"
            annotation_by_page[page_id] = rel(xml_path) if xml_path.exists() else ""
            line_text_by_page[page_id] = parse_cvl_annotation(xml_path) if xml_path.exists() else {}

        for page_path in sorted(page_dir.glob("*.tif")):
            page_id = page_path.stem
            add_row(
                rows,
                source_id="CVL-1.1",
                source_subset=subset,
                official_split=split,
                sample_type="page",
                sample_id=page_id,
                writer_id=page_id.split("-", 1)[0],
                image_path=rel(page_path),
                transcription_format="",
                label_status="word_level_annotations" if annotation_by_page[page_id] else "annotation_missing",
                annotation_path=annotation_by_page[page_id],
            )

        for line_path in sorted((ROOT / "sources/cvl" / subset / "lines").glob("*/*.tif")):
            line_id = line_path.stem
            match = re.fullmatch(r"(.+)-(\d+)", line_id)
            if not match:
                raise ValueError(f"Unexpected CVL line image name: {line_path}")
            page_id = match.group(1)
            groups = line_text_by_page.get(page_id, {}).get(line_id, [])
            if len(groups) == 1:
                text, status = groups[0], "labeled"
            elif len(groups) > 1:
                text, status = "", "multiple_regions_review"
            else:
                text, status = "", "line_text_missing"
            add_row(
                rows,
                source_id="CVL-1.1",
                source_subset=subset,
                official_split=split,
                sample_type="line",
                sample_id=line_id,
                parent_id=page_id,
                writer_id=page_id.split("-", 1)[0],
                image_path=rel(line_path),
                transcription=text,
                transcription_format="plain_text" if text else "",
                label_status=status,
                annotation_path=annotation_by_page.get(page_id, ""),
            )

        for word_path in sorted((ROOT / "sources/cvl" / subset / "words").glob("*/*.tif")):
            stem = word_path.stem
            match = re.fullmatch(r"(\d+-\d+)-(\d+)-(\d+)-(.+)", stem)
            if not match:
                raise ValueError(f"Unexpected CVL word image name: {word_path}")
            page_id, line_index, _word_index, text = match.groups()
            line_id = f"{page_id}-{line_index}"
            add_row(
                rows,
                source_id="CVL-1.1",
                source_subset=subset,
                official_split=split,
                sample_type="word",
                sample_id=stem,
                parent_id=line_id,
                writer_id=page_id.split("-", 1)[0],
                image_path=rel(word_path),
                transcription=text,
                transcription_format="plain_text",
                label_status="labeled",
                annotation_path=annotation_by_page.get(page_id, ""),
            )

    crop_dir = ROOT / "sources/cvl_cropped/pages"
    for crop_path in sorted(crop_dir.glob("*.tif")):
        match = re.fullmatch(r"(\d+-\d+)-cropped", crop_path.stem)
        if not match:
            raise ValueError(f"Unexpected CVL cropped page name: {crop_path}")
        page_id = match.group(1)
        subset = "trainset" if page_splits.get(page_id) == "train" else "testset"
        split = page_splits.get(page_id, "")
        add_row(
            rows,
            source_id="CVL-1.1-cropped",
            source_subset=subset if split else "split_unavailable",
            official_split=split,
            sample_type="cropped_page",
            sample_id=crop_path.stem,
            parent_id=page_id,
            writer_id=page_id.split("-", 1)[0],
            image_path=rel(crop_path),
            label_status="word_level_annotations" if annotation_by_page.get(page_id) else "annotation_missing",
            annotation_path=annotation_by_page.get(page_id, ""),
        )

    washington = ROOT / "sources/washingtondb"
    line_truth: dict[str, str] = {}
    for line in (washington / "ground_truth/transcription.txt").read_text(encoding="utf-8").splitlines():
        sample_id, separator, text = line.partition(" ")
        if not separator:
            raise ValueError(f"Malformed WashingtonDB line transcription: {line!r}")
        line_truth[sample_id] = text
    word_truth: dict[str, str] = {}
    for line in (washington / "ground_truth/word_labels.txt").read_text(encoding="utf-8").splitlines():
        sample_id, separator, text = line.partition(" ")
        if not separator:
            raise ValueError(f"Malformed WashingtonDB word label: {line!r}")
        word_truth[sample_id] = text

    fold_membership: dict[str, dict[str, str]] = defaultdict(dict)
    for fold in range(1, 5):
        for split in ("train", "valid", "test"):
            path = washington / f"sets/cv{fold}/{split}.txt"
            for sample_id in path.read_text(encoding="utf-8").splitlines():
                fold_id = f"cv{fold}"
                previous_split = fold_membership[sample_id].get(fold_id)
                if previous_split and previous_split != split:
                    raise ValueError(f"WashingtonDB split overlap in cv{fold}: {sample_id}")
                fold_membership[sample_id][fold_id] = split

    for image_path in sorted((washington / "data/line_images_normalized").glob("*.png")):
        sample_id = image_path.stem
        text = line_truth.get(sample_id, "")
        add_row(
            rows,
            source_id="WashingtonDB-v1.0",
            source_subset="cross_validation",
            sample_type="line",
            sample_id=sample_id,
            image_path=rel(image_path),
            transcription=text,
            transcription_format="character_separated_source_tokens" if text else "",
            label_status="labeled" if text else "transcription_missing",
            annotation_path=rel(washington / "ground_truth/transcription.txt"),
            fold_splits=json.dumps(fold_membership.get(sample_id, {}), sort_keys=True),
        )
    for image_path in sorted((washington / "data/word_images_normalized").glob("*.png")):
        sample_id = image_path.stem
        line_id = sample_id.rsplit("-", 1)[0]
        text = word_truth.get(sample_id, "")
        add_row(
            rows,
            source_id="WashingtonDB-v1.0",
            source_subset="cross_validation",
            sample_type="word",
            sample_id=sample_id,
            parent_id=line_id,
            image_path=rel(image_path),
            transcription=text,
            transcription_format="character_separated_source_tokens" if text else "",
            label_status="labeled" if text else "label_missing",
            annotation_path=rel(washington / "ground_truth/word_labels.txt"),
            fold_splits=json.dumps(fold_membership.get(line_id, {}), sort_keys=True),
        )

    return rows


def main() -> None:
    rows = build_rows()
    seen_paths: set[str] = set()
    counts: Counter[tuple[str, str, str]] = Counter()
    for row in rows:
        if row["image_path"] in seen_paths:
            raise ValueError(f"Duplicate manifest image path: {row['image_path']}")
        seen_paths.add(row["image_path"])
        if not (ROOT / row["image_path"]).is_file():
            raise FileNotFoundError(ROOT / row["image_path"])
        counts[(row["source_id"], row["sample_type"], row["label_status"])] += 1

    manifest = ROOT / "manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.DictWriter(output, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Wrote {len(rows):,} samples to {manifest}")
    for (source_id, sample_type, label_status), count in sorted(counts.items()):
        print(f"{source_id:24} {sample_type:12} {label_status:28} {count:>7,}")


if __name__ == "__main__":
    main()
