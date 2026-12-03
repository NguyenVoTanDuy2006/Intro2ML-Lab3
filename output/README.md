# Output artifacts

Generated experiment artifacts, downloaded Kaggle outputs, checkpoint dataset snapshots, notebook snapshots, and spec history are grouped by purpose. Existing files were moved without deleting or replacing artifacts. Checkpoint weights, archives, training runs, raw logs, and notebook snapshots remain local artifacts; the Git commit includes the benchmark result bundle and this index only.

## Layout

- `benchmark/runs/<benchmark-id>/` contains one benchmark's `summary.csv`, `predictions.csv`, `run_manifest.json`, and preflight report.
- `benchmark/logs/` contains the Kaggle notebook execution log for that benchmark.
- `checkpoint-datasets/fast-fwa/source/archive/` contains the original checkpoint archive; `source/extracted/` contains its extracted weights and metadata.
- `checkpoint-datasets/fast-fwa/v9/`, `v10/`, and `v11/` are preserved local snapshots of the fast FWA checkpoint dataset.
- `training-runs/ocr/` and `training-runs/sen/` hold OCR/SEN training outputs; `training-runs/fwa/global/` and `training-runs/fwa/local/` hold FWA runs by variant.
- `kaggle/notebook-snapshots/` holds downloaded Kaggle notebooks and their kernel metadata.
- `spec-history/003/` holds spec 003 backups and implementation validation notes.

## Latest benchmark

Run `iam-benchmark-20261202T144202294355Z-f6ae650c` completed on 2026-12-02. Its result table is in `benchmark/runs/iam-benchmark-20261202T144202294355Z-f6ae650c/summary.csv`.
