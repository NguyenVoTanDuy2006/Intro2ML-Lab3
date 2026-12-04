"""Prepare split-ZIP and directory-structured Kaggle packages for CVL."""

from __future__ import annotations

import heapq
import json
import shutil
import zipfile
from pathlib import Path


BASE = Path(__file__).resolve().parents[1] / "data" / "newDataset"
SOURCE_ZIP = BASE / "cvl-kaggle-upload" / "sources.zip"
SOURCE_PACKAGE = BASE / "cvl-kaggle-upload"
SPLIT_PACKAGE = BASE / "cvl-kaggle-upload-10parts"
TREE_PACKAGE = BASE / "cvl-kaggle-upload-structured"
PART_COUNT = 10
COPY_BUFFER_SIZE = 4 * 1024 * 1024


def write_metadata(package: Path, *, title: str, dataset_id: str, description: str) -> None:
    metadata = {
        "title": title,
        "id": dataset_id,
        "subtitle": "CVL handwriting recognition data for Lab 3",
        "description": description,
        "licenses": [{"name": "other"}],
    }
    (package / "dataset-metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def copy_package_metadata(package: Path) -> None:
    for filename in ("manifest.csv", "metadata.json"):
        shutil.copy2(SOURCE_PACKAGE / filename, package / filename)


def write_split_archives() -> None:
    SPLIT_PACKAGE.mkdir(parents=True, exist_ok=False)
    copy_package_metadata(SPLIT_PACKAGE)

    bins: list[list[zipfile.ZipInfo]] = [[] for _ in range(PART_COUNT)]
    sizes = [0] * PART_COUNT
    heap = [(0, index) for index in range(PART_COUNT)]
    heapq.heapify(heap)

    with zipfile.ZipFile(SOURCE_ZIP) as source:
        for info in source.infolist():
            current_size, index = heapq.heappop(heap)
            bins[index].append(info)
            sizes[index] += info.compress_size
            heapq.heappush(heap, (current_size + info.compress_size, index))

        archives = [
            zipfile.ZipFile(
                SPLIT_PACKAGE / f"sources_part_{index + 1:02d}.zip",
                "w",
                compression=zipfile.ZIP_DEFLATED,
                compresslevel=1,
                allowZip64=True,
            )
            for index in range(PART_COUNT)
        ]
        try:
            for index, members in enumerate(bins):
                destination = archives[index]
                for info in members:
                    with source.open(info, "r") as input_file:
                        with destination.open(info, "w", force_zip64=True) as output_file:
                            shutil.copyfileobj(input_file, output_file, COPY_BUFFER_SIZE)
        finally:
            for archive in archives:
                archive.close()

    write_metadata(
        SPLIT_PACKAGE,
        title="CVL Handwriting Recognition Lab 3 (10 ZIP Parts)",
        dataset_id="nvduykhoa/cvl-handwriting-recognition-lab3-10parts",
        description=(
            "CVL 1.1 and its cropped-page companion, partitioned into 10 independent ZIP files. "
            "Each ZIP preserves paths under sources/; the parts together reconstruct the full "
            "source tree. The manifest records the official split and transcriptions. "
            "Non-commercial research and teaching use; source terms apply."
        ),
    )
    (SPLIT_PACKAGE / "README.md").write_text(
        "# CVL Handwriting Recognition Dataset — 10 ZIP Parts\n\n"
        "This package contains the CVL-only manifest and ten independent ZIP archives. "
        "Every archive preserves its member paths under `sources/`; combine all ten to "
        "reconstruct the source tree. Kaggle may unpack uploaded ZIP files automatically.\n\n"
        "There are 116,585 manifest rows: 114,981 from CVL 1.1 and 1,604 cropped pages. "
        "WashingtonDB is excluded. Preserve the official CVL train/test split. "
        "The source readme states CC BY-NC 3.0 Unported and requests citation of Kleber et al. "
        "The cropped companion archive has no separate readme.\n",
        encoding="utf-8",
    )


def write_structured_package() -> None:
    TREE_PACKAGE.mkdir(parents=True, exist_ok=False)
    copy_package_metadata(TREE_PACKAGE)
    with zipfile.ZipFile(SOURCE_ZIP) as source:
        for info in source.infolist():
            path = Path(info.filename)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unsafe path in source archive: {info.filename!r}")
        source.extractall(TREE_PACKAGE)

    write_metadata(
        TREE_PACKAGE,
        title="CVL Handwriting Recognition Lab 3 (Structured)",
        dataset_id="nvduykhoa/cvl-handwriting-recognition-lab3-structured",
        description=(
            "CVL 1.1 and its cropped-page companion in an extracted directory tree under "
            "sources/cvl/ and sources/cvl_cropped/. The manifest records the official split "
            "and transcriptions. Non-commercial research and teaching use; source terms apply."
        ),
    )
    (TREE_PACKAGE / "README.md").write_text(
        "# CVL Handwriting Recognition Dataset — Structured\n\n"
        "Source files are laid out under `sources/cvl/` and `sources/cvl_cropped/`; "
        "`manifest.csv` paths are relative to this package root. This package contains "
        "116,585 manifest rows: 114,981 from CVL 1.1 and 1,604 cropped pages. "
        "WashingtonDB is excluded. Preserve the official CVL train/test split. "
        "The source readme states CC BY-NC 3.0 Unported and requests citation of Kleber et al. "
        "The cropped companion archive has no separate readme.\n",
        encoding="utf-8",
    )


def main() -> None:
    for package in (SPLIT_PACKAGE, TREE_PACKAGE):
        if package.exists():
            raise FileExistsError(f"Output already exists; move it aside before rebuilding: {package}")
    write_split_archives()
    write_structured_package()
    print(f"Prepared split-ZIP package: {SPLIT_PACKAGE}")
    print(f"Prepared structured package: {TREE_PACKAGE}")


if __name__ == "__main__":
    main()
