# Lab 3: tập dữ liệu gốc

`data/newDataset/` groups CVL 1.1, the CVL cropped-page images, and WashingtonDB v1.0 as one dataset package. Every row in `manifest.csv` has the collection label **tập gốc**. The images remain grouped by source and image level so their original IDs, annotations, and split rules stay traceable.

```text
data/newDataset/
├── README.md
├── metadata.json
├── manifest.csv
├── build_manifest.py
├── raw/                         # Original ZIP archives, unchanged
└── sources/
    ├── cvl/
    │   ├── readme.txt
    │   ├── trainset/{pages,lines,words,xml}/
    │   └── testset/{pages,lines,words,xml}/
    ├── cvl_cropped/
    │   └── pages/                # 1,604 cropped TIFF page images
    └── washingtondb/
        ├── README.txt
        ├── data/{line_images_normalized,word_images_normalized}/
        ├── ground_truth/{transcription.txt,word_labels.txt}
        └── sets/cv1/ ... sets/cv4/
```

## Contents

| Source | Images | Labels and split information |
|---|---:|---|
| CVL 1.1 | 1,604 pages, 13,473 lines, 99,904 words | PAGE XML has word text and geometry. The official `trainset` and `testset` directories are preserved. |
| CVL cropped pages | 1,604 pages | Paired by page ID with CVL PAGE XML and the CVL train/test designation. The XML coordinates refer to the corresponding original page, not a transformed crop coordinate system. |
| WashingtonDB v1.0 | 656 lines, 4,894 words | 656 line transcriptions, 4,894 word labels, and official disjoint train/valid/test lists for each of four folds. |
| **Total** | **122,135 images** | One manifest; source files stay in their source folders. |

CVL has 13,439 line images with one matching text region, 1 line image with multiple XML text regions (marked for review), and 33 line images without a matching text region. All 99,904 CVL word images have a text label. Page-level rows point to their PAGE XML and are marked `word_level_annotations`; their `transcription` cell is blank because the package does not synthesize a page transcript.

Two CVL word-image pairs share the same annotation IDs but have different word text in their filenames. Both files and both labels are retained in the manifest; do not deduplicate on annotation ID alone.

## Manifest

`manifest.csv` has one row per image. Image and annotation paths are relative to `data/newDataset/`.

- `dataset_label`: always `tập gốc`.
- `source_id`, `source_subset`, `official_split`: identify source and its provided split.
- `sample_type`, `sample_id`, `parent_id`, `writer_id`: describe the image and its relation to a page or line.
- `transcription`, `transcription_format`, `label_status`: preserve the source label as supplied. WashingtonDB's character-separated token notation is kept raw; no normalization is applied.
- `annotation_path`: links CVL line, word, or page records to the original PAGE XML, and WashingtonDB samples to the appropriate ground-truth file.
- `fold_splits`: JSON text with the WashingtonDB assignment for `cv1` through `cv4`; each is `train`, `valid`, or `test`.

Rebuild the manifest after changing extracted files:

```bash
python data/newDataset/build_manifest.py
```

Use the official splits. In particular, do not combine WashingtonDB samples across folds before evaluation, and do not use CVL's `testset` to choose model settings.

## Sources and use

- **CVL**: the bundled readme permits non-commercial research under CC BY-NC 3.0 Unported and requests citation of Kleber et al., *CVL-Database: An Off-line Database for Writer Retrieval, Writer Identification and Word Spotting* (ICDAR 2013). The cropped archive has no separate readme; verify that the same terms cover it before redistribution.
- **WashingtonDB**: the bundled readme permits non-commercial research and teaching and requests citation of Fischer et al., *Lexicon-Free Handwritten Word Spotting Using Character HMMs* (Pattern Recognition Letters, 2012).

The original ZIP archives are retained under `raw/`. This package does not grant redistribution rights beyond the source terms.

## Kaggle-safe upload package

Build an upload-only package without changing `sources.zip`, the extracted source files, or the canonical manifest:

```bash
python data/newDataset/prepare_kaggle_upload.py
```

The script writes `data/newDataset/kaggle-upload/`. In that package it replaces apostrophes in ZIP entry paths with underscores and updates only the manifest's `image_path` values. It preserves `sample_id`, transcription labels, and image contents. Upload this folder with the Kaggle CLI; do not upload the original `data/newDataset/` folder for this dataset version.

## CVL-only upload variants

To compare split archives with an extracted directory layout, prepare two CVL-only packages from `cvl-kaggle-upload/`:

```bash
python scripts/prepare_cvl_kaggle_variants.py
```

The script writes `cvl-kaggle-upload-10parts/` with ten independent ZIP files and `cvl-kaggle-upload-structured/` with the same `sources/` tree extracted. Both packages include the CVL manifest and dataset metadata. The source ZIP and canonical package are left unchanged. The generated packages are local upload artifacts and are excluded from version control.

## Kaggle package

The Kaggle upload is named **Lab 3 Handwriting Recognition Collection** and is kept private. Its root contains this README, `metadata.json`, `manifest.csv`, `build_manifest.py`, and `sources.zip`. The ZIP entries start with `sources/`, so extracting it at the destination root creates the same `sources/cvl/`, `sources/cvl_cropped/`, and `sources/washingtondb/` tree shown above. The original archives under `raw/` stay in the local package and are omitted from Kaggle because the extracted files are already included.

In a Kaggle notebook, set `DATASET_ROOT` to the mounted dataset folder, then extract and copy the small package files into writable storage:

```bash
DATASET_ROOT=/kaggle/input/lab3-handwriting-recognition-collection
WORK_ROOT=/kaggle/working/lab3-handwriting-recognition-collection
mkdir -p "$WORK_ROOT"
cp "$DATASET_ROOT"/{README.md,metadata.json,manifest.csv,build_manifest.py} "$WORK_ROOT"/
unzip -q "$DATASET_ROOT/sources.zip" -d "$WORK_ROOT"
```

The resulting image paths remain relative to the package root at `$WORK_ROOT`.
