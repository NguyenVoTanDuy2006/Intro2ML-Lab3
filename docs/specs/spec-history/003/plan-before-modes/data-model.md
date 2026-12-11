# Data Model: IAM OCR Benchmark

## Entities

### Benchmark Run

One execution comparing all five OCR variants under a shared evaluation protocol.

| Field | Meaning | Validation |
|---|---|---|
| `benchmark_id` | Unique identity for this evaluation | Non-empty; unique among saved results |
| `dataset_fingerprint` | Identity of IAM split/files used | Must match the re-audited IAM input |
| `test_split_name` | Test partition identifier | Must be the established IAM test split |
| `usable_test_count` | Number of accepted test lines | Must be identical for every completed model |
| `image_size` | Preprocessed image dimensions | Exactly `[1,124,1751]` per line |
| `alphabet` / `blank_id` | CTC output mapping | Same mapping as all five checkpoint contracts; `_` at index 0 |
| `decode_protocol` | Greedy CTC and transcript normalization | One shared value for all variants; map IAM `|` separators to spaces, preserve case/punctuation/characters, do not lowercase or normalize punctuation, and split WER tokens on whitespace |
| `timing_protocol` | Device, batch, warm-up and measured passes | Same settings for all variants |
| `runtime` | Python, PyTorch, CUDA, image and GPU details | Captured at run start |
| `status` | `configured`, `preflight`, `evaluating`, `complete`, or `incomplete` | State transition rules below |

### Model Variant

Defines the expected inference architecture and method for one comparison arm.

| Variant | Architecture identity | Variant-specific contract |
|---|---|---|
| `M1` | `OCRModel` | `use_ham=false`, `use_visual_context=false` |
| `M2` | `OCRModel` | `use_ham=true`, `use_visual_context=false` |
| `M3` | `OCRModel` | `use_ham=true`, `use_visual_context=true` |
| `M4-global` | `FWAJointModel` | M3 recognizer + SEN + global-only Bridge |
| `M4-local` | `FWAJointModel` | M3 recognizer + SEN + Connection 2 Bridge, `tau=3` |

All variants have 81 CTC output classes and must return finite `[T,B,81]` logits. Architecture identity and switches must match the selected checkpoint contract exactly.

### Selected Checkpoint

The validation-selected, locked training artifact consumed by one model variant.

| Field | Meaning | Validation |
|---|---|---|
| `variant` | Model variant this checkpoint belongs to | Must map to exactly one `Model Variant` |
| `source` | Kaggle input dataset/kernel and file path | File must exist and be readable |
| `sha256` | Checkpoint content identity | Must match the lock/manifest and computed file hash |
| `selected_epoch` | Epoch selected from validation | Positive integer; equals manifest/lock metadata |
| `validation_cer`, `validation_wer` | Selection evidence | Read from validation record; never recomputed on test |
| `run_contract` | Immutable training configuration | Must match architecture, alphabet, image size, dataset fingerprint, and style |
| `completion_status` | Training/selection state | Must be complete and checkpoint locked |

Relationships: one benchmark run references exactly five selected checkpoints, one per model variant. M4 checkpoints are separate joint-training outputs and do not replace the M3 OCR initialization record stored in their contracts.

### IAM Test Line

One usable image/transcript row from the test partition.

| Field | Meaning | Validation |
|---|---|---|
| `line_id` | Stable IAM line identifier | Unique within the split |
| `image_path` | IAM line image input | File exists and decodes |
| `reference_text` | Ground-truth transcript after mapping IAM `|` separators to spaces | Preserve case/punctuation/characters; every character exists in the declared alphabet |
| `status` | Source annotation status | Only `ok` rows enter evaluation |
| `split` | Dataset partition | Must equal test; no train/validation rows permitted |

### Prediction Record

One model's output for one IAM test line.

| Field | Meaning | Validation |
|---|---|---|
| `line_id` | IAM row key | Must refer to a test line |
| `variant` | Producing model | One of the five declared variants |
| `reference_text` | Ground truth used for scoring | Same text for all five model predictions on the line |
| `prediction_text` | Greedy CTC transcript | Decoded with shared alphabet/blank and normalization |
| `char_errors`, `reference_chars` | Per-line character edit count and denominator | Non-negative; denominator equals normalized reference length |
| `word_errors`, `reference_words` | Per-line word edit count and denominator | Non-negative; one shared whitespace-tokenization rule |

The complete run contains one prediction record for every usable test line and every model variant: `usable_test_count × 5` rows.

### Benchmark Result

Aggregate result for one variant in one benchmark run.

| Field | Meaning | Validation |
|---|---|---|
| `variant` | Model identifier | Exactly one of M1/M2/M3/M4-global/M4-local |
| `evaluated_count` | Lines fully processed | Equals `usable_test_count` for complete status |
| `char_errors`, `reference_chars`, `cer` | Corpus character metric | `cer = 100 × char_errors / reference_chars`; store/display on a 0–100 percentage scale |
| `word_errors`, `reference_words`, `wer` | Corpus word metric | `wer = 100 × word_errors / reference_words`; store/display on a 0–100 percentage scale |
| `timing_passes` | Measured inference passes | Same configured count across variants |
| `median_forward_seconds` | Median elapsed forward time | Positive and excludes image file reads/preprocessing |
| `milliseconds_per_line` | Median forward time normalized by lines | Derived from median time and line count |
| `lines_per_second` | Throughput | Derived from line count and median forward time |
| `status` | Per-model result state | Complete only if every test line succeeded |

## State Transitions

```text
configured
  -> inputs_validated
  -> all_models_preflighted
  -> evaluating
  -> complete
```

- Any missing/invalid checkpoint, contract mismatch, strict-load failure, or preflight failure transitions the run to `incomplete` before IAM test access.
- Any `ok` test row with a missing/unreadable image, missing transcript, or out-of-alphabet character transitions the run to `incomplete`; record the line ID and error, and do not skip or repair that row.
- Any model failure during evaluation marks that model and the overall run `incomplete`; a partial five-row benchmark must not be published as complete.
- The run may reach `complete` only when all five models have predictions for the same complete set of usable test line IDs.

## Invariants

- A checkpoint cannot be assigned to multiple variant identities.
- M4-global and M4-local are distinct model variants and cannot share a checkpoint lock.
- No benchmark prediction or aggregate metric can be used to modify checkpoint selection.
- Corpus metrics are recomputable from saved prediction records.
