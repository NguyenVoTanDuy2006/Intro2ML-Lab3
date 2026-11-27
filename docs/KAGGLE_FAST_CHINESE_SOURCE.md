# FAST Chinese HTR source bundle

This Dataset contains the implemented Python package, configuration profiles, and clean notebooks for the Chinese handwriting recognition pipeline. It does **not** include CASIA/ICDAR archives, generated manifests, checkpoints, credentials, or training outputs. Attach the authorized CASIA data Dataset separately.

Use Kaggle CLI profile `nvtd`; the verified Kaggle owner slug is `nvtd1796`, so the Dataset ID is `nvtd1796/fast-chinese-source`.

## Contents

```text
README.md
bundle-manifest.json
fast-chinese-source.zip
```

The ZIP expands to `src/lab3/chinese/`, `configs/chinese/`, `notebook/chinese/01`–`06`, `pyproject.toml`, `uv.lock`, and this README at its root. When Kaggle expands the uploaded ZIP automatically, these files can appear under `/kaggle/input/fast-chinese-source/fast-chinese-source/`; the notebook bootstrap searches for that nested layout and also handles an unexpanded ZIP. Notebook 07/M7 writer-code adaptation is not included because it remains optional and unimplemented.

## Use on Kaggle

1. Add this source Dataset and the authorized CASIA Dataset as notebook inputs.
2. Run a source notebook from `notebook/chinese/`. Its bootstrap detects Kaggle's nested extracted folder or unpacks the ZIP into `/kaggle/working/fast-chinese-source`. Set `LAB3_SOURCE_ROOT` only if you use a different location.
3. Set `LAB3_CASIA_ROOT` to the mounted CASIA folder containing `HWDB1.0/` and `HWDB2.0/`; the currently uploaded layout is `/kaggle/input/datasets/nvtd1796/casia-hwdb-offline-archives/raw`. The parser accepts original ZIP archives and extracted `.gnt`/`.dgrl` files. Keep artifacts under `/kaggle/working/chinese/`.
4. Start with `LAB3_PROFILE=smoke` or `preflight`. Full training remains locked until the CASIA pilot report passes the documented gates.

For example, unzip the archive in a setup cell before running a training notebook:

```python
from pathlib import Path
from zipfile import ZipFile

input_root = Path("/kaggle/input/fast-chinese-source")
source_zip = input_root / "fast-chinese-source.zip"
source_root = Path("/kaggle/working/fast-chinese-source")
source_root.mkdir(parents=True, exist_ok=True)
with ZipFile(source_zip) as archive:
    archive.extractall(source_root)
```

Then set `LAB3_SOURCE_ROOT=/kaggle/working/fast-chinese-source` in the notebook configuration. The prepared notebooks also search for this extracted source layout. Keep the source Dataset and CASIA Dataset as separate inputs.

## Evaluation protocols

Notebook 06 keeps `casia_dev`, `icdar2013_full`, and `writer_support_query` in separate reports. Model comparisons require a fixed evaluation manifest and identical line IDs. Full ICDAR scoring requires an explicit opt-in and a checkpoint locked before evaluation; do not tune decoding or choose a model from ICDAR results.

## Verification

From the repository root:

```bash
PYTHONPATH=src .venv/bin/python scripts/package_chinese_dataset.py
PYTHONPATH=src .venv/bin/python -m unittest discover -s tests/chinese -p 'test_*.py'
```

The release ZIP carries `bundle-manifest.json` with SHA-256 hashes for every packaged file. The package script verifies those hashes and imports representative modules from a clean extraction before release.

## License and data terms

The Kaggle metadata uses `other`. This means this upload grants no open-source license to its source files; all rights remain with their respective authors. The FAST paper, CASIA format, and imported research references remain the property of their authors and institutions. CASIA sample data is excluded and remains governed by the terms that apply to the downloader. Do not make the Dataset public or redistribute source/data unless you have the required rights.
