# IAM OCR Benchmark Run Contract

This is the run-time contract for `notebook/benchmark-iam-ocr.ipynb`. It evaluates already trained weights only; it has no training or checkpoint-selection mode.

## Required Inputs

| Input | Contract |
|---|---|
| IAM dataset | Existing IAM line dataset with established split lists and annotation metadata. Re-audit fingerprint and usable test count before evaluation. |
| M1 checkpoint | Validation-selected/locked OCR M1 checkpoint; contract flags are `use_ham=false`, `use_visual_context=false`. |
| M2 checkpoint | Validation-selected/locked OCR M2 checkpoint; contract flags are `use_ham=true`, `use_visual_context=false`. |
| M3 checkpoint | Validation-selected/locked OCR M3 checkpoint; contract flags are `use_ham=true`, `use_visual_context=true`. |
| M4-global checkpoint | Completed, validation-selected/locked FWA global-only joint checkpoint with M3 recognizer and SEN. |
| M4-local checkpoint | Completed, validation-selected/locked FWA Connection 2 joint checkpoint with M3 recognizer and SEN; `tau=3`. |

Each checkpoint path, run manifest, selection/lock metadata and expected SHA-256 are explicit configuration values. Do not select the most recently modified weight or infer model identity from filename alone.

## Model Dispatch and Strict Loading

| Variant | Instantiate | Required validation |
|---|---|---|
| M1 | `OCRModel(classes=81, use_ham=False, use_visual_context=False)` | Contract, flags, classifier mapping and state dict match the M1 training artifact |
| M2 | `OCRModel(classes=81, use_ham=True, use_visual_context=False)` | Contract, HAM modules, classifier mapping and state dict match M2 |
| M3 | `OCRModel(classes=81, use_ham=True, use_visual_context=True)` | Contract, fusion/classifier shape and state dict match M3 |
| M4-global | `FWAJointModel(style_variant="global", tau=None)` | Joint recognizer/SEN/Bridge state dict and global style contract match |
| M4-local | `FWAJointModel(style_variant="connection2_tau3", tau=3)` | Joint state dict, Connection 2 contract and `tau=3` match |

- Strict-load each checkpoint into its own matching model. Missing/unexpected keys, tensor-shape mismatch, wrong alphabet/blank, wrong source variant, or wrong style are fatal for that model.
- M4 is the complete joint model; do not replace it with M3 recognizer weights or compute the style path from another checkpoint.
- Run one model at a time; set evaluation behavior explicitly before forward calls.
- Require both Kaggle T4 GPUs as `device_ids=[0,1]`; fail preflight if either is unavailable.
- Preflight every model on a synthetic global batch `[16,1,124,1751]` before reading any IAM test image or transcript. Observe and verify 8 input samples on each GPU.
- Wrap each model so each replica returns batch-first logits `[B,T,C]`; DataParallel gathers along dimension 0. Transpose gathered logits to `[T,B,C]` only after gathering, before CTC decoding.
- Expected preflight output for every variant is finite CTC logits `[222,16,81]` after gather (or an equivalent verified time length if a compatible training contract explicitly records another length). M4-global additionally checks SEN sequence and broadcast adapter shapes. M4-local checks SEN sequence, `tau=3`, and three width-aligned adapter outputs for the trained CNN widths.
- Only if all five preflights pass may the notebook construct/iterate the IAM test loader.

## Shared Evaluation Protocol

| Setting | Contract |
|---|---|
| Input shape | `[1,124,1751]`, exactly the preprocessing contract recorded by the selected OCR/FWA runs |
| Dataset | Established IAM test partition only; include only usable `ok` rows; report raw and usable counts and fingerprint |
| Augmentation | Disabled |
| Alphabet | Exact IAM character sequence and class ordering from the training contracts; 81 classes |
| CTC blank | `_` at class index 0 |
| Decoder | Greedy CTC: collapse adjacent repeats, then remove blank; no language model or lexicon |
| Transcript handling | Convert IAM `|` word separators to spaces; preserve case, punctuation, and characters in references/hypotheses; do not lowercase or normalize punctuation; split WER tokens on whitespace; save reference text so metrics can be recomputed |
| Metric aggregation | Corpus CER/WER percentage = `100 × total edit errors / total reference characters or words`; store/display on a 0–100 scale and report numerators, denominators, and evaluated line count |
| Selection | No checkpoint selection, threshold adjustment or preprocessing tuning on test |

- If any selected `ok` test row has a missing/unreadable image, missing transcript, or out-of-alphabet character, mark the run incomplete and record its line ID/error; do not silently skip or repair the row.

## Timing Protocol

- Use both Kaggle T4 devices (GPU IDs `[0,1]`) for every variant with `torch.nn.DataParallel`; fail if either GPU is unavailable.
- Use global batch size 16 (8 samples per GPU) for evaluation and timing, with 10 warm-up batches and 3 full measured passes per model.
- Return batch-first logits from each replica so DataParallel gathers along the batch dimension; transpose to CTC `[T,B,C]` only after gather.
- Include model scatter/gather overhead in forward timing; exclude image disk reads, preprocessing, transcript decoding and edit-distance calculation.
- Synchronize both GPUs before and after each timed pass; record both device identities and runtime versions.
- Report median seconds per full pass, milliseconds per line, lines per second and observed shards. Timing is comparative for this T4×2 protocol and may include DataParallel overhead.

## Outputs

Write under `/kaggle/working/benchmark/<benchmark_id>/`:

- `summary.csv`: one result row for each of the five variants, with CER/WER stored/displayed as percentages on a 0–100 scale, only when all five are complete.
- `predictions.csv`: line ID, shared reference, and one hypothesis per variant, plus per-line edit counts where practical.
- `run_manifest.json`: dataset audit/fingerprint, checkpoint paths/hashes/epochs/contracts, architecture dispatch, metric/decoder rules, timing settings, runtime/device and completion status.
- `failure_report.json`: diagnostic information if inputs, preflight, or evaluation fail; never present an incomplete run as a completed five-model comparison.

Every completed model must have the same set and count of unique test line IDs. Aggregate metrics must be recomputable from `predictions.csv`.
