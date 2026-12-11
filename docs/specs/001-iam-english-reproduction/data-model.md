# Data Model: FAST IAM OCR and SEN Experiments

This document describes the records passed through the OCR, SEN and FWA notebooks. It does not prescribe a new persistent database; inputs and outputs remain files plus checkpoint metadata.

## Entities

### IAM Line Record

One IAM line image with its label and writer metadata.

| Field | Type | Rules |
|---|---|---|
| `line_id` | string | Unique within the IAM source, e.g. `a01-000u-00`. |
| `image_path` | path | Must resolve to a readable grayscale image. |
| `transcript` | string | Transcript from IAM metadata; `|` is normalized to a space as in the author loader. Every character must exist in the OCR alphabet. |
| `writer_id` | string | IAM writer identifier used for split auditing and SEN labels. |
| `source_status` | enum/string | Preserve raw status; only `ok` records enter train/validation/test under the accepted protocol. |
| `partition` | enum | `ocr_train`, `validation1`, `validation2`, `test`, `sen_train`, or `sen_holdout`. |

Validation rules: fail on missing image/metadata, duplicate IDs within a partition, unexpected transcript character, or OCR writer leakage across the four official partitions. Report raw IDs, `ok` rows and any further SEN holdout exclusions separately.

### OCR Vocabulary

Ordered character-to-index mapping shared by M1–M3.

| Field | Type | Rules |
|---|---|---|
| `symbols` | ordered string | Exact IAM alphabet/order from author code. |
| `blank_symbol` | string | `_`, index 0. |
| `class_count` | integer | 81 including CTC blank. |

Validation rules: mappings must be one-to-one; encoded target lengths must equal transcript length; CTC input length must equal emitted time steps; every sample must satisfy CTC alignment feasibility. Greedy decode collapses consecutive repeats before removing blank.

### SEN Writer Mapping

Mapping of IAM writer IDs in usable SEN training samples to classifier labels.

| Field | Type | Rules |
|---|---|---|
| `writer_to_index` | mapping | Stable mapping derived from eligible writer IDs; record and fingerprint it with the run. |
| `class_count` | integer | 283 for the selected IAM split and architecture. |
| `holdout_ids` | list of `line_id` | Subset of the 500 raw train holdout IDs, `ok` only, with writer represented by at least one usable SEN train record. |

Validation rules: no image appears in both SEN train and holdout; every holdout writer has a train class; holdout labels index into `[0, 282]`. Current audit predicts 448 usable holdout rows after `ok` filtering and excluding the writer without a usable train image; recompute this from the mounted data before training and log the result.

### Recognizer Variant

An OCR model and its immutable architectural switches.

| Field | Type | Rules |
|---|---|---|
| `name` | enum | `M1`, `M2`, or `M3`. |
| `use_ham` | bool | False for M1; True for M2/M3. Includes both SEB and parameter-free spatial attention placement from the author model. |
| `use_visual_context` | bool | False for M1/M2; True for M3. |
| `trunk_manifest` | mapping | Conv/stage topology, normalization, residuals, pooling, two BiLSTMs, feature dimensions and source revision. |
| `classifier_input_dim` | integer | 512 for M1/M2; 1024 for M3. |
| `class_count` | integer | 81. |

Validation rules: the selected switch combination must match its named ablation; logits are expected as `[T, B, 81]`, with the spec's target time dimension verified by a real forward pass before training.

### FWA Joint Model

One joint adaptation run initialized from an M3 recognizer checkpoint and an independently trained SEN checkpoint.

| Field | Type | Rules |
|---|---|---|
| `recognizer_checkpoint` | checkpoint reference | Must be train-mode M3 with HAM and visual/context enabled. |
| `sen_checkpoint` | checkpoint reference | Must be train-mode SEN with the same IAM fingerprint and writer mapping. |
| `style_sequence` | tensor | SEN BiLSTM sequence; temporal mean is global style, while local style uses the three points at `t−τ`, `t`, `t+τ`. |
| `bridge` | model | Independently transforms global/local style, concatenates them and projects three biases for `b0_c1`, `b1_c1`, `b1_c2`. |
| `trainable_components` | list | M3 recognizer, SEN encoder and Bridge; writer classifier frozen because it is not on the CTC style path. |
| `selection_metric` | mapping | Minimum validation1 CER; WER and then earlier epoch break ties. |

Validation rules: strict-load both source state dicts; reject checkpoint mode/task/variant/image/vocabulary/fingerprint/writer-map mismatches; record both source hashes. FWA produces logits `[222,B,81]`. τ=3, replicate boundaries and width interpolation are explicit reproduction choices, not IAM parameters published in the paper.

### Experiment Run

One immutable training attempt (or resumable series of Kaggle sessions) for a named model.

| Field | Type | Rules |
|---|---|---|
| `run_id` | string | Stable across resume; unique for a new config. |
| `task` | enum | `ocr`, `sen` or `fwa`. |
| `variant` | enum/nullable | `M1/M2/M3` for OCR; `M3+SEN` for FWA; null for SEN. |
| `seed` | integer | 42 for the current reproduction suite. |
| `dataset_fingerprint` | string | Fingerprint of split IDs/labels and protocol; does not replace image integrity checks. |
| `config` | mapping | Image size, batch/global/per-device, optimizer, LR, epochs, augmentation, precision, GPU topology, and architecture options. |
| `runtime` | mapping | Python, PyTorch, CUDA, GPU names/memory, and relevant image/library versions. |
| `history` | ordered records | Per-epoch train loss, validation objective/metrics, elapsed time, and peak GPU memory. |
| `selected_checkpoint` | checkpoint reference | OCR/FWA: min validation1 CER, WER tie-break, earliest epoch; SEN: max holdout top-1 accuracy. |
| `source_checkpoints` | list/nullable | FWA only: M3 and SEN checkpoint paths plus SHA-256 hashes. |
| `test_metrics` | mapping/nullable | OCR/FWA only, filled after checkpoint is locked; never used for selection. |

Validation rules: resume requires exact run-contract match (task, variant/architecture, split fingerprint, seed, image size, batch, LR, vocabulary/writer map, preprocessing, source hash). A changed config starts a new `run_id`.

### Checkpoint

Serializable model/training state stored in Kaggle working output.

| Field | Type | Rules |
|---|---|---|
| `kind` | enum | `best` or `last`. |
| `model_state` | mapping | Model weights; OCR, SEN or joint FWA model. |
| `optimizer_state` | mapping | Required for resumable `last`; may be retained in `best` metadata as needed. |
| `epoch` | integer | Last completed training epoch. The notebooks checkpoint only at epoch boundaries; resume starts at the next epoch and does not restore partial-epoch batches. |
| `run_contract` | mapping | Config and dataset/source fingerprint required to permit resume. |
| `selection_metric` | mapping | Validation result that made checkpoint best; absent until first full validation. |

Validation rules: writes are atomic; model reload is strict; `best` is selected only from validation, and `last` is the only resume point. Smoke/preflight artifacts carry their mode and cannot be used to resume a train run. Smoke checkpoints are tagged `mode=smoke` and cannot be resumed as a full train run.

## Relationships and flow

```text
IAM Line Records ──filter/split──> OCR partitions ──> M1 | M2 | M3 ──> OCR Run ──> best OCR checkpoint
             └──filter/map──────> SEN train + holdout ──> SEN Run ──> best SEN checkpoint
best M3 checkpoint + best SEN checkpoint ──> FWA joint CTC ──> validation1-selected checkpoint ──> locked test metrics
```

The SEN checkpoint is an independent output in this feature. It is not loaded into M3 or used for joint adaptation here.
