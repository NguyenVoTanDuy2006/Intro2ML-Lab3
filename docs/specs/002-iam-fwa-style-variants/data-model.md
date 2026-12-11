# Data Model: IAM FWA Style Variants

This feature adds no persistent database. Its entities describe the notebook configuration, Kaggle input records, and saved experiment artifacts.

## Entities

### StyleVariant

Represents one FWA bridge configuration.

| Field | Type / allowed value | Validation |
|---|---|---|
| `name` | `global` or `connection2_tau3` | Reject any other value before model construction. |
| `uses_global_style` | Boolean | `true` for both variants. |
| `uses_local_style` | Boolean | `false` for `global`; `true` for `connection2_tau3`. |
| `tau` | Integer or not applicable | Must equal 3 when local style is enabled. |
| `connection` | `global_only` or `connection_2` | Connection 2 transforms global/local representations independently, then concatenates them. |

### SourceCheckpoint

Represents a selected pretraining artifact used to initialize both FWA variants.

| Field | Type | Validation |
|---|---|---|
| `kind` | `M3` or `SEN` | Both kinds are required. |
| `path` | Kaggle input path | File must exist and load with strict model-state compatibility. |
| `sha256` | 64-character digest | Stored in run contract to prevent resume from a changed source. |
| `dataset_fingerprint` | Digest/string | Must match the FWA IAM input fingerprint. |
| `model_contract` | Structured metadata | Must match input size, alphabet/writer mapping and expected architecture. |

### IAMLineRecord

Represents one usable IAM line sample.

| Field | Type | Validation |
|---|---|---|
| `line_id` | String | Unique within the dataset snapshot. |
| `image` | Grayscale line image | Preprocessed to 1×124×1751 under the existing notebook rules. |
| `transcript` | String | All characters must belong to the fixed 81-class alphabet; CTC target must fit the emitted sequence length. |
| `writer_id` | String | Used for audit and SEN mapping compatibility. |
| `partition` | `ocr_train`, `validation1`, `validation2`, or `test` | Must come from the established IAM split files; test cannot be used for selection. |
| `status` | Usable/status record | Only usable `ok` records are included in model batches. |

### FwaRunConfig

Represents one independently resumable FWA run.

| Field | Type | Validation |
|---|---|---|
| `run_name` | String | Contains the selected style identity; unique across the two variants. |
| `style_variant` | `StyleVariant` | Included in the immutable run contract. |
| `tau` | Integer or not applicable | `3` only for `connection2_tau3`. |
| `seed` | Integer | Same value (`42`) for both comparison runs. |
| `train_batch_size` | Integer | `16`. |
| `validation_batch_size` | Integer | `4`; final test uses the same bounded evaluation batch. |
| `learning_rate` | Float | `0.0005` with RMSProp. |
| `target_epochs` | Integer | `400`; resumed sessions count toward this total. |
| `dataset_fingerprint` | Digest/string | Must match input records at resume. |
| `m3_checkpoint_sha256`, `sen_checkpoint_sha256` | Digests | Must match source files at resume. |

### FwaEpochRecord

Represents one completed epoch in `history.json`.

| Field | Type | Validation |
|---|---|---|
| `epoch` | Integer | Monotonic and within the run target. |
| `train_loss` | Finite scalar | CTC sum recorded with the existing normalized reporting fields. |
| `validation_loss` | Finite scalar | Measured on validation1. |
| `validation_cer`, `validation_wer` | Percent values | Aggregated over the full validation1 split; checkpoint selection uses CER, then WER, then earlier epoch. |
| `runtime`, `peak_gpu_memory` | Scalars/optional | Preserve existing notebook observability. |

### FwaCheckpointBundle

Represents a resumable or selected checkpoint.

| Field | Type | Validation |
|---|---|---|
| `model_state` | State mapping | Strictly matches selected variant architecture. |
| `optimizer_state` | State mapping | Present for `last.pt` resume. |
| `epoch`, `history`, `best_key` | Integer/list/key | Restored together on resume. |
| `run_contract` | Structured config | Exact match required, including variant, tau, batch sizes, data fingerprint and source hashes. |
| `rng_state` | RNG state | Restored for continued training. |
| `locked_sha256` | Digest, selected checkpoint only | Required before final test evaluation. |

## Relationships and Lifecycle

- One `FwaRunConfig` references exactly one M3 checkpoint, one SEN checkpoint, one IAM dataset fingerprint, and one `StyleVariant`.
- A comparison consists of two independent `FwaRunConfig` instances with identical data/source/training fields and different `style_variant` values and output identities.
- Each run transitions through `configured → preflight_passed → training/resumable → checkpoint_selected_and_locked → test_evaluated`.
- Preflight failure stops the run before training. Contract mismatch rejects resume. Final test evaluation is permitted only after locking the validation-selected checkpoint.
