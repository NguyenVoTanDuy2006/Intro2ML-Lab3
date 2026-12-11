# IAM OCR Benchmark Run Contract

This is the run-time contract for `notebook/benchmark-iam-ocr.ipynb`. It evaluates already trained weights only; it has no training or checkpoint-selection mode.

## Mode Configuration

The configuration cell exposes `MODE = "preflight"  # preflight | benchmark`. Accept exactly those two strings and validate at entry before GPU/model operations or IAM access. Unsupported values produce an `incomplete` configuration failure without falling back to another mode.

| Mode | Shared checks | IAM access | Successful terminal state |
|---|---|---|---|
| `preflight` (default) | Runtime, v13 checkpoint evidence, strict load, all five synthetic forwards | None, including dataset discovery/audit | `preflight_passed` |
| `benchmark` | Repeat every shared check on this invocation | Audit/preprocess/evaluate only after every model passes | `complete` after full test coverage |

Capture mode once for the invocation. Generate a fresh run ID/directory when `BENCHMARK_ID` is blank. Refuse a nonempty directory for an explicit ID before execution, preserving its existing artifacts. Reset stage/variant/completed-sample diagnostics for every call.

## Required Inputs

| Input | Contract |
|---|---|
| IAM dataset | Required only for `benchmark`: `khangl123/iam-dataset`, established line images/splits/metadata. Re-audit fingerprint/count after all preflights. `preflight` must succeed without this attachment. |
| M1 checkpoint | Validation-selected/locked OCR M1 checkpoint; contract flags are `use_ham=false`, `use_visual_context=false`. |
| M2 checkpoint | Validation-selected/locked OCR M2 checkpoint; contract flags are `use_ham=true`, `use_visual_context=false`. |
| M3 checkpoint | Validation-selected/locked OCR M3 checkpoint; contract flags are `use_ham=true`, `use_visual_context=true`. |
| M4-global checkpoint | Completed, validation-selected/locked FWA global-only joint checkpoint with M3 recognizer and SEN. |
| M4-local checkpoint | Completed, validation-selected/locked FWA Connection 2 joint checkpoint with M3 recognizer and SEN; `tau=3`. |

Both modes use `CHECKPOINT_DATASET="nvtd1796/iam-fast-fwa-checkpoints"` and `CHECKPOINT_DATASET_VERSION=13`. `MODEL_INPUTS` entries are `(relative_best_path, selected_epoch, sha256)` tuples pinned in the notebook, not paths to separately supplied lock files.

| Variant | Best path | Selected epoch | Evidence relative to variant folder |
|---|---|---|---|
| M1 | `M1/best.pt` | 192 | `metadata.json`, `best_selection.json`, pinned `last.pt` for completion/early stop |
| M2 | `M2/best.pt` | 153 | `metadata.json`, `best_selection.json`, `run_manifest.json` |
| M3 | `M3/best.pt` | 222 | `metadata.json`, `best_selection.json`, `run_manifest.json` |
| M4-global | `M4/global/best.pt` | 334 | `run_manifest.json`, including embedded `checkpoint_lock` |
| M4-local | `M4/local/best.pt` | 356 | `run_manifest.json`, including embedded `checkpoint_lock` |

Resolve `CHECKPOINT_ROOT` override or the existing nested/flat Kaggle mounts. Verify SHA-256 before safe CPU loading, then check contract/selection/completion evidence. Do not choose newest files or infer model identity from a filename. The separate `SEN/` peer folder is provenance; each M4 joint checkpoint already supplies the inference SEN/Bridge state.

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
- Only `benchmark` mode may discover IAM or construct/iterate the test loader, after all five preflights pass. `preflight` saves reports and returns at that boundary. A prior successful preflight never bypasses validation on a later benchmark.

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

## Accuracy Execution Protocol

- Both modes require GPU IDs `[0,1]` on two Tesla T4s and global batch 16. Synthetic preflight must verify 8/8 shards for each model.
- Set `eval()` and use `torch.no_grad()` for all forwards. Evaluate one model at a time and release its GPU references before constructing the next model; allocator cache is not evidence that live models remain loaded.
- Benchmark preprocesses the shared test list into CPU batches and transfers one batch per forward. It executes one accuracy pass per model; the final eight-image batch is evaluated in full.
- No timing warm-up, repeated speed passes, latency or throughput columns. Synthetic CTC loss is only a readiness diagnostic.

## Outputs

Run and artifact field meanings follow [data-model.md](../data-model.md).

Write under `/kaggle/working/benchmark/<benchmark_id>/`:

- `summary.csv` (complete benchmark only): one result row for each of the five variants, with CER/WER stored/displayed as percentages on a 0–100 scale, only when all five are complete.
- `predictions.csv` (complete benchmark only): line ID, shared reference, and one hypothesis per variant, plus per-line edit counts where practical.
- `run_manifest.json`: mode, run ID, transitions, runtime/devices, checkpoint source/version/paths/hashes/epochs/contracts/evidence and preflight reports. In benchmark, also store actual dataset audit/fingerprint, metric/decoder rules and output paths. Preserve provenance as soon as checkpoint validation completes.
- `preflight_report.json`: saved in either mode once all five synthetic checks pass, before IAM discovery. Contains run ID, mode, report status `passed` and per-model strict load/logits/shards/loss/style checks.
- `failure_report.json`: mode, run ID, requested stage, variant where applicable, completed count, error type/message, available line ID and traceback. Save with an incomplete manifest on configuration/input/preflight/evaluation failure.

Successful `preflight` writes only readiness artifacts (`preflight_report.json`, `run_manifest.json`), returns `mode`, `status=preflight_passed` and directory, and prints a readiness message. It must not emit metric CSVs, a full benchmark completion message or observed IAM audit data.

Successful `benchmark` returns `mode`, `status=complete`, directory and five summaries. A benchmark that fails after synthetic readiness may retain that preflight report as evidence, while its run manifest remains incomplete and no partial accuracy CSVs are published. Failure cleanup only affects files created by this invocation; previously saved runs are preserved.

Every completed model must have the same set and count of unique test line IDs. Aggregate metrics must be recomputable from `predictions.csv`.
