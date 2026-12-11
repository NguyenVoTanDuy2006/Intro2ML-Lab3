# Benchmark Artifact Contract

Each run has a unique directory and `run_manifest.json`. Use atomic temporary-file replacement for JSON reports. All CSV text is UTF-8 (BOM permitted for spreadsheet readers); use CSV quoting for punctuation, quotes, commas and raw references.

| Artifact | Contents / publication rule |
| --- | --- |
| run_manifest.json | mode/status/transitions, config/runtime, checkpoint/source hashes, snapshot and policy, group denominators, ordered coverage, output hashes |
| preflight_report.json | five model checks, logits, observed shards, style/adapter checks; present only after all checks pass |
| coverage.csv | exactly one decision per source row, source/split/type/language, reason and key |
| coverage_report.json | totals/group counts, expected/observed snapshot, OOV stats and eligible-list digest |
| reference_policy.json | full grammar/map, rendering decisions, policy version/hash and evidence |
| eligible_samples.csv | locked ordered 101,044 rows with source keys/raw references/canonical references/group/split metadata |
| predictions.csv.partial | streamed diagnostics during evaluation; never advertised as complete |
| predictions.csv | finalized only after five full model coverages and reconciliation; 505,220 rows |
| summary.csv | final five overall model rows |
| summary_by_group.csv | final twenty model/group rows |
| failure_report.json | incomplete status, stage, model, sample key or batch keys, counts, error type/message/traceback |

Summary columns: variant, scope, source_id, sample_type, checkpoint_epoch, checkpoint_sha256, evaluated_count, cer_percent, wer_percent, char_errors, reference_chars, word_errors, reference_words, status. Overall scope has no source/type. Include notes that overall content overlaps across line/word levels and result is IAM-to-collection transfer with German excluded.

Prediction columns and validation rules are in data-model.md. On each completed model compare ordered key digest/count with eligible_samples; counts alone are insufficient. Re-read staged predictions to verify error totals/group denominators before publishing. Failure leaves only explicit partial predictions, no final summaries. Manifest `complete` is written last and is required even if final CSVs already exist after an interrupted rename. No resume or automatic upload is part of this feature; a rerun uses a fresh directory.
