# CASIA-HWDB Offline Handwriting Archives

Kaggle dataset ID: `nvtd1796/casia-hwdb-offline-archives`

This bundle contains the original CASIA archive files for research on offline Chinese handwriting recognition. The archives contain GNT isolated-character files and DGRL handwritten-page files. They are grouped by dataset and source partition, kept in their source formats, and are not converted to PNG, CSV, or another annotation format.

## Contents

| Archive group | Files | Members in local ZIP inventory | Format and role |
|---|---|---:|---|
| HWDB1.0 | `Gnt1.0TrainPart1.zip`, `Gnt1.0TrainPart2.zip`, `Gnt1.0TrainPart3.zip`, `Gnt1.0Test.zip` | 420 | `.gnt` isolated-character samples |
| HWDB1.1 | `Gnt1.1TrainPart1.zip`, `Gnt1.1TrainPart2.zip`, `Gnt1.1Test.zip` | 300 | `.gnt` isolated-character samples |
| HWDB1.2 | `Gnt1.2TrainPart1.zip`, `Gnt1.2TrainPart2.zip`, `Gnt1.2Test.zip` | 300 | `.gnt` isolated-character samples |
| HWDB2.0 | `HWDB2.0Train.zip` | 1,677 | `.dgrl` handwritten text pages with line-level annotations |
| HWDB2.1 | `HWDB2.1Train.zip` | 1,200 | `.dgrl` handwritten text pages with line-level annotations |
| HWDB2.2 | `HWDB2.2Train.zip` | 1,199 | `.dgrl` handwritten text pages with line-level annotations |
| ICDAR 2013 offline text | `Competition13Line.zip` | 300 | `.dgrl` competition/evaluation pages |

The local inventory contains **14 ZIP archives**, **5,396 member files**, and about **10.60 GB (9.88 GiB) compressed**. ZIP headers report about **36.49 GB** of uncompressed member data. These are inventory figures from the supplied archives, not a claim that every member has been decoded or independently CRC-checked.

Local upload-folder layout:

```text
data/
├── README.md
├── dataset-metadata.json
└── raw/
    ├── HWDB1.0/
    │   ├── train/
    │   │   ├── Gnt1.0TrainPart1.zip
    │   │   ├── Gnt1.0TrainPart2.zip
    │   │   └── Gnt1.0TrainPart3.zip
    │   └── test/
    │       └── Gnt1.0Test.zip
    ├── HWDB1.1/
    │   ├── train/
    │   │   ├── Gnt1.1TrainPart1.zip
    │   │   └── Gnt1.1TrainPart2.zip
    │   └── test/
    │       └── Gnt1.1Test.zip
    ├── HWDB1.2/
    │   ├── train/
    │   │   ├── Gnt1.2TrainPart1.zip
    │   │   └── Gnt1.2TrainPart2.zip
    │   └── test/
    │       └── Gnt1.2Test.zip
    ├── HWDB2.0/
    │   └── train/HWDB2.0Train.zip
    ├── HWDB2.1/
    │   └── train/HWDB2.1Train.zip
    ├── HWDB2.2/
    │   └── train/HWDB2.2Train.zip
    └── ICDAR2013/
        └── test/Competition13Line.zip
```

The current Kaggle Dataset mount includes the `raw/` wrapper from the upload folder. The notebook's `DATA_ROOT` should point to that `raw/` directory, which contains the HWDB/ICDAR groups directly:

```text
/kaggle/input/datasets/nvtd1796/casia-hwdb-offline-archives/raw/
├── HWDB1.0/
│   ├── train/ (GNT archives or extracted `.gnt` files)
│   └── test/  (GNT archive or extracted `.gnt` files)
├── HWDB1.1/
│   ├── train/ (GNT archives or extracted `.gnt` files)
│   └── test/  (GNT archive or extracted `.gnt` files)
├── HWDB1.2/
│   ├── train/ (GNT archives or extracted `.gnt` files)
│   └── test/  (GNT archive or extracted `.gnt` files)
├── HWDB2.0/train/ (DGRL archive or extracted `.dgrl` files)
├── HWDB2.1/train/ (DGRL archive or extracted `.dgrl` files)
├── HWDB2.2/train/ (DGRL archive or extracted `.dgrl` files)
└── ICDAR2013/test/ (DGRL archive or extracted `.dgrl` files)
```

For this mount, set `LAB3_CASIA_ROOT=/kaggle/input/datasets/nvtd1796/casia-hwdb-offline-archives/raw`. Notebook 01 can also recognize this Kaggle path automatically. If Kaggle exposes a different mount name, point `LAB3_CASIA_ROOT` at the directory containing `HWDB1.0/` and `HWDB2.0/`.

The archive names preserve the source partition labels. Follow the split and evaluation protocol of the experiment using this data; do not infer that a file named `Test` is available for training. For reproducing the Chinese FAST study, keep `Competition13Line.zip` as the independent text-line evaluation set and do not use it to select models or tune decoding.

## Source and citation

Source: [CASIA Online and Offline Chinese Handwriting Databases](https://nlpr.ia.ac.cn/databases/handwriting/Download.html). The CASIA page describes GNT as the offline character-data format and DGRL as the offline text-page format. The ICDAR competition archive is provided as offline text data.

Please acknowledge the database with the recommended reference:

> C.-L. Liu, F. Yin, D.-H. Wang, and Q.-F. Wang, “CASIA online and offline Chinese handwriting databases,” *Proceedings of the 11th International Conference on Document Analysis and Recognition (ICDAR)*, Beijing, China, 2011, pp. 37–41.

## Use and redistribution conditions

CASIA retains copyright of the sample data. CASIA's [conditions of academic use](https://www.nlpr.ia.ac.cn/databases/handwriting/Application_form.html) restrict samples to the named applicant's research group and research purposes, prohibit commercial use, and require appropriate acknowledgement. This bundle does not relicense those samples. Kaggle's `other` license entry is used to avoid assigning a Creative Commons or other open license to data that the uploader does not own.

Before uploading, confirm that storing the files on Kaggle is allowed by the agreement that applies to your CASIA download. Keep the Kaggle dataset private unless CASIA has explicitly authorized public redistribution; do not add `--public` to the command below. If the agreement does not permit third-party cloud hosting, do not upload the archives.

## Create the Kaggle dataset

The Kaggle owner slug is `nvtd1796`. In `kgs`, use the local profile `nvtd` to select its credentials. From the repository root, after confirming that the CASIA agreement permits this hosting:

```bash
kaggle datasets create -p data --dir-mode zip
```

The command does not include `--public`; Kaggle CLI creates a private dataset by default. `dataset-metadata.json` is consumed as metadata, not uploaded as a data file. `README.md` is uploaded separately. `--dir-mode zip` wraps the local `raw/` directory in a temporary archive. Its entries begin with paths such as `HWDB1.0/train/Gnt1.0TrainPart1.zip`, so Kaggle's unpacked input should expose the grouped dataset folders directly at the dataset root, without an extra `raw/` prefix. Kaggle says uploaded archives are unpacked with their internal paths preserved. If it also expands a source ZIP, its `.gnt` or `.dgrl` members should remain under that archive's dataset/partition folder; check the file listing once uploaded because nested-archive handling was not tested here. The CLI documentation describes the metadata `id` as the owner/organization slug plus a unique dataset slug.

Kaggle mounts attached data under `/kaggle/input` as read-only. Do not upload an empty `processed/` directory with this source dataset. Generate parser manifests, small preview images, optional caches, and checkpoints under `/kaggle/working/casia-hwdb-offline-archives/processed/` (or a separate output dataset). The current Kaggle documentation lists 20 GB of working storage, so stream the original archives and create caches only when they fit; do not copy the full uncompressed corpus into `working` by default.

Kaggle documentation: [dataset metadata format](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets_metadata.md) and [dataset creation command](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md).
