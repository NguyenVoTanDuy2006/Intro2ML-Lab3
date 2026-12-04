# FAST Chinese notebook pipeline

The notebooks orchestrate shared Python code under `src/lab3/chinese/`. They are ordered by artifact dependency; run each stage from the same source bundle and pass the prepared directory and checkpoint/report locations to the next stage.

| Notebook | Output / next dependency |
|---|---|
| `01_prepare_casia.ipynb` | Inventory ZIP archives or extracted `.gnt`/`.dgrl` files, then build writer-safe manifests, vocabulary and shared frame plan. Required by all later stages. |
| `02_train_hmm_phmm.ipynb` | M0/M1 emissions, tied state map, forced alignment and decoder artifacts. Required by M2 and evaluation. |
| `03_train_cnn_phmm.ipynb` | M2 checkpoint and development prediction export. |
| `04_train_sen.ipynb` | M3 writer classifier, embeddings and development report. |
| `05_train_fast.ipynb` | FAST E13/E14 or selected M4/M5/M6 × tau matrix. Requires M2 and M3 checkpoints. |
| `06_evaluate_chinese.ipynb` | Protocol-separated CER and prediction exports from frozen line sets and checkpoints. |

## Running

Attach the source Dataset and authorized CASIA Dataset separately. Kaggle may expose the source ZIP as `/kaggle/input/fast-chinese-source/fast-chinese-source/`; the notebook bootstrap detects this nested extracted layout or unpacks the ZIP into Kaggle writable storage. Notebook 01 recognizes the configured CASIA mount at `/kaggle/input/datasets/nvtd1796/casia-hwdb-offline-archives/raw`; set `LAB3_CASIA_ROOT` if your mount differs. The reader accepts both original ZIP containers and extracted `.gnt`/`.dgrl` files, so it does not re-extract the corpus. Keep `LAB3_ARTIFACT_ROOT` under `/kaggle/working/chinese/`. When running locally, set `LAB3_SOURCE_ROOT` to the repository root or run from it.

Choose `LAB3_PROFILE=smoke`, `preflight`, `pilot`, or `full`. Smoke uses tiny bounded inputs. Preflight checks real inputs and resources. Pilot uses fixed subsets and writes resumable artifacts. Notebook 01 can use `full` to prepare manifests for the entire corpus; this does not start training. Full model training in notebooks 02–06 remains locked until the CASIA pilot acceptance report is reviewed and explicitly supplied in the training config.

Each notebook prints its artifact inputs and output paths. Export or attach the prior stage artifacts when Kaggle sessions restart; do not assume `/kaggle/working` persists across sessions. Keep ICDAR out of fitting and model selection. Notebook 06 requires a frozen line-ID file, its manifest hash, per-model predictions and the exact checkpoint files. Full ICDAR and writer support/query CER remain separate.

## Pilot gates

Before full training, require writer split isolation, finite M0/M1 CER on a fixed dev set, at least 95% valid alignment coverage on the declared pilot subset, positive support for all required HMM states/garbage classes, finite neural losses and successful checkpoint reload/resume. Record RAM, VRAM, disk, elapsed time, line/frame counts, scheduler trajectory and decode failures. Keep at least 20% resource headroom. See `specs/002-fast-chinese-notebooks/quickstart.md` for the full acceptance table and run commands.

M7 writer-code adaptation remains optional and has no notebook in this release. It requires a separate fixed support/query protocol before implementation or comparison.
