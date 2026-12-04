# IAM English FAST checkpoints

FAST model checkpoints organized by model stage. Model selection is based on validation data.

## Folder layout

- `M1/` contains the base OCR recognizer, validation-selected `best.pt`, and `last.pt` from the epoch 252 early-stopped run.
- `M2/` contains the OCR recognizer with HAM.
- `M3/` contains the OCR recognizer with HAM and visual/context fusion.
- `SEN/` contains the writer-style encoder used by M4.
- `M4/global/` and `M4/local/` contain the Global and Local FWA fine-tunes. Each includes `best.pt`, resumable `last.pt`, `history.json`, and `run_manifest.json`.

M1 validation CER/WER: 5.4515% / 20.2885%. M2: 4.7203% / 18.1790%. M3: 4.6044% / 17.6361%. SEN writer-ID top-1: 76.34%.

M4 Global completed 400/400 epochs. Best epoch 334 with validation CER 4.4201% and WER 17.0002%. M4 Local completed 400/400 epochs. Best epoch 356 with validation CER 4.4498% and WER 16.7675%.

`checkpoint_index.json` lists artifact paths, sizes, hashes, and validation records. `SHA256SUMS.txt` covers every artifact in this dataset. IAM images are not included.
