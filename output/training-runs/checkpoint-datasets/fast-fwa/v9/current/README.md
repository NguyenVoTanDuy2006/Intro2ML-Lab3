# IAM FAST FWA checkpoints

## Global

Global fine-tune with BatchNorm recalibration, initialized at epoch 119 and trained through epoch 326/400.

- `global/last.pt` continues training from epoch 327. Attach this version and keep `RESUME="auto"` in the corresponding Global fine-tune notebook.
- `global/best.pt` is epoch 140. Validation CER/WER: 4.5241% / 17.3104%.
- `global/history.json` retains epochs 1–119 inherited from initialization and epochs 120–326 from this fine-tune.

## Local

Local Connection 2 (tau=3) with BatchNorm recalibration, trained through epoch 288/400.

- `local/last.pt` continues training from epoch 289. Use `RESUME="auto"` with the Local notebook that recognizes the flat dataset layout, or set `RESUME` to the mounted `local/last.pt`.
- `local/best.pt` is epoch 258, with validation CER 4.5330% and WER 17.1242%.
- `local/history.json` includes inherited epochs 1–19 and fine-tune epochs 20–288.

See `checkpoint_index.json` and `SHA256SUMS.txt` for provenance and file hashes.
