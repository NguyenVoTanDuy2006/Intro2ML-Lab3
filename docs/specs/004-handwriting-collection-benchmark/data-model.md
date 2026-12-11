# Data Model: Collection Benchmark

## CollectionSnapshot

Fields: dataset_ref, declared_version (nullable until Kaggle version confirmed), collection_id, manifest_sha256, metadata_sha256, referenced_content_sha256, readme/split hashes, expected_counts, logical_root, representation (`directory` or `zip`), archive hash if present. Unique identity is the pinned logical hashes, not dataset title or counts alone.

Validate hashes before inference. No code path auto-upgrades a snapshot. Store the evaluation collection identity separately from each checkpoint's training IAM fingerprint.

## SourceSample

Fields copied from manifest: dataset_label, source_id, source_subset, official_split, sample_type, sample_id, parent_id, writer_id, image_path, transcription, transcription_format, label_status, annotation_path, fold_splits. Added: sample_key (`source_id + ':' + image_path`), language, source_text_code for CVL.

Relationships: line belongs to page; word belongs to line; cropped page links original page. Washington fold memberships stay attached without duplicating images. Validate supported schema/source/type, unique key/path, safe relative paths, annotation existence and all four Washington memberships. Known duplicate annotation IDs do not imply duplicate image keys.

## CoverageDecision

One row per sample: sample_key, source/type/split, language, decision, reason, source_text_code, annotation_path. Precedence: German text 6 → `excluded_german`; then page/cropped → `unscorable_page`; then known missing/multiple label → corresponding `unscorable_*`; otherwise valid labeled line/word → `eligible`. Unexpected malformed labels/data are failures, not a new exclusion bucket.

Counts are checked against snapshot. German ambiguous/empty-label lines count once under German. Current non-German inventory contains no multiple-region line. Audit explains every row even when inference fails later.

## ReferencePolicy and EligibleSample

Policy: id, complete token_map, grammar, evidence, rendering decisions and canonical policy SHA. EligibleSample extends SourceSample with raw_reference, reference_text, reference_oov_characters and policy_id. Preserve Unicode and case; do not encode real references as CTC targets. Policy must be fixed before predictions exist.

Eligible list follows manifest order; digest canonical lines of JSON arrays `[sample_key, reference_text]` with ensure_ascii=false and compact separators, UTF-8 plus LF. Pin count 101,044 and record reference character/word denominators for all four groups.

## CheckpointInput

variant, relative_path, selected_epoch, sha256, training_contract, training_dataset_fingerprint, selection_evidence, completion_evidence. M1/M2/M3 and M4 global/local map to existing IAM model definitions; five identities are never substituted. Model execution is eval-only with normalization buffers frozen.

## Prediction and ScoreAccumulator

Prediction: sample_key, source_id, sample_type, image_path, sample_id, official_split, fold_splits, language, variant, policy_id, raw_reference, reference_text, prediction_text, char_errors, reference_chars, word_errors, reference_words. All error/count fields are nonnegative integers; reference denominators positive.

Accumulator keyed by variant and scope (`overall` or one of four groups), fields count/char_errors/reference_chars/word_errors/reference_words. CER/WER are derived with 100×sum(errors)/sum(reference units); may exceed 100%. Five overall rows, twenty group rows.

## BenchmarkRun

run_id, mode, created_utc, runtime, config, snapshot, checkpoint_inputs, preflight, policy, eligible_digest, ordered_coverage_by_model, outputs, transitions, failure. A run directory must be absent or empty at allocation; never reuse an occupied ID.

State transitions:

`configured → runtime_validated → inputs_validated → all_models_preflighted`

- preflight: `→ preflight_passed` (terminal, no collection access).
- benchmark: `→ collection_audited → evaluating → reconciling → complete`.
- any failure after allocation: `→ incomplete` (terminal, stage/model/sample or batch/progress/error recorded).

Model progress counters reset per variant; release model and tensors in finally. Partial files are diagnostic only. Final output consumers require `status=complete` and matching hashes/counts.
