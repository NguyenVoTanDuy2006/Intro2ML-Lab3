# Implementation checkpoint

**Feature:** FAST Chinese notebooks and Kaggle source release

**Branch:** `train-ocr/sen-hctr`
**Checkpoint date:** 2026-11-25

## Completed and verified

- Tasks T001–T032 are checked complete in `tasks.md`.
- US1 data preparation is implemented. Notebook `01_prepare_casia.ipynb` was executed on a bounded real CASIA sample; its DGRL reader accepts the documented `DGRL` header and the observed CASIA `DGR` variant.
- US2 graph/GMM/EM, transition learning, full-covariance statistics, exact PHMM state tying, tied-GMM initialization/re-estimation, forced alignment, free decoding, state priors, and CER are implemented.
- Exact chunked merge selection matches exhaustive scoring on fixtures; the dynamic merge heap stores block minima and lazily invalidates affected entries.
- Full Chinese test suite: **65 tests passed**. `compileall` passed for `src/lab3/chinese` and `tests/chinese`.
- `uv.lock` is current. Local `chinese-notebooks` dependencies and PyTorch CPU are installed for smoke verification; Kaggle remains the intended full-training runtime.

## Current implementation point

T033–T040 are complete. Notebook 02 runs M0/M1, alignment, and GMM–PHMM development decoding. M2 adds the specified 14-convolution CNN–PHMM, frame-weighted CE, logical-batch SGD with physical microbatch accumulation, 4,000-step LR decay, provenance-checked epoch-boundary checkpoints, prior-corrected shared decoding, prediction JSONL, and Notebook 03 with independent M1 artifact-root/profile controls.

## Remaining gates and work

1. Implement M3 SEN, FAST, ablations, evaluation, and bundle scripts according to the remaining task IDs.
2. Run the approved bounded CASIA pilot only after the pipeline's preflight gates pass. Do not run full training or final ICDAR evaluation as part of implementation.
3. Package source only after license validation and an extracted-layout bundle smoke. Kaggle upload remains unperformed.

No training checkpoint or dataset has been committed or published. Local CASIA data and `artifacts/chinese/` remain ignored by Git.

## Resume update — 2026-11-25

- T033–T034 completed: resumable M0/M1/alignment/decode runner and Notebook 02 are implemented.
- Added three synthetic runner tests covering iteration resume with transition parameters, M1 state tying/alignment shards, and refusing to overwrite a checkpoint when `resume=off`.
- Verification: all **65 tests passed**; `compileall` passed; all four Notebook 02 code cells compile and the notebook has clean, empty outputs.
- The bounded Notebook 02 smoke succeeded earlier; this did not constitute a pilot.
- Next implementation task at that checkpoint: T035–T036 (CNN–PHMM and training tests).

## M2 implementation update — 2026-11-25

- T035–T036 were written first and failed because the CNN model/trainer APIs did not exist; T037–T040 then implemented them.
- `CNNPHMM` matches the specified 14 Conv / 4 Pool stack, 700→500→K head, BN settings, and supports the M1 tied-state count. CNN logits become log-likelihood scores by subtracting M1 tied-state priors before the shared decoder.
- `FrameBatchTrainer` accumulates physical microbatches into one logical SGD update, steps LR decay by optimizer batches, masks invalid targets, logs singleton BatchNorm fallbacks, and atomically checkpoints model/optimizer/scheduler/RNG/provenance at epoch boundaries.
- `CNNStageRunner` verifies M1 reports, checkpoint checksums, state-map and prior dimensions, alignment manifests and shards, data/config fingerprints, and reads M2 targets from M1 shards. It writes development predictions and corpus CER reports.
- Notebook 03 supports smoke/preflight/pilot/full profiles, train/dev/all stages, independent M1 artifact roots and profile modes, and concise reports. All 10 cells validate and compile with clean outputs.
- Verification: all **79 Chinese tests passed**; `compileall` and `git diff --check` passed. A bounded M2 integration smoke consumed a real M1 alignment artifact through a synthetic frame reader: 4 frames, 1 optimizer step, 25 tied states, checkpoint write and resume both succeeded. A separate 2-frame CPU forward/backward through the actual 14-layer CNN produced finite loss.
- No development CER is claimed: the available smoke manifest has zero `ocr_dev` lines, and this checkout has no CASIA raw archives in `data/`. The US3 end-to-end dev-decode checkpoint still needs a bounded development-line run when those inputs are mounted. No pilot or full training was run.
- Next task: T041–T042 (SEN model/training tests).

## M3 implementation update — 2026-11-25

- T041–T046 are complete and checked in `tasks.md`: SEN CNN/custom-GRU, masked writer-ID training, dual-unit scheduler audit, strict checkpoint resume, and Notebook 04.
- Verification before pausing: 93 Chinese tests passed; `compileall` passed; notebooks 01–04 have clean outputs and valid code cells. SEN runner integration trained/evaluated a synthetic bounded example, and the actual SEN architecture completed a tiny CPU forward/backward smoke.
- This is implementation and synthetic-smoke evidence only. The checkout has no raw CASIA archives, so no real SEN pilot or OCR development CER was run.
- FAST has not been started. Next task is T047: add failing FAST model/context/fusion tests, followed by T048 training/freeze/resume tests, then T049–T051 implementation and Notebook 05.
- No full training, final ICDAR evaluation, Kaggle packaging, or upload has been performed.

## FAST core implementation update — 2026-11-25

- T047–T051 are complete and checked in `tasks.md`. FAST implements both local-context conventions, all three fusion strategies, five Conv1–5 style adapters, the frozen M2/BN path, line-level valid-state CE, and immutable E13/E14 checkpoint resume.
- `FASTStageRunner` validates M1 alignment/state artifacts and the M2/M3 reports/checkpoints, checks CASIA writer/split contracts, uses only the `fast_train` line manifest, runs shared PHMM dev decoding, and records M2/M3/data/config/source-code hashes plus model parameter counts.
- Notebook 05 exposes fusion, tau, context, profile, stage, target epochs, session epochs, resume, and mounted M2/M3 artifact paths in its configuration cell.
- Verification at this checkpoint: **107 Chinese tests passed**; `compileall`, `git diff --check`, and validation/syntax checks for notebooks 01–05 passed. FAST tests cover exact baseline logits with zero adapters, frozen M2 and BN, gradient routing through multiple frame chunks, M2/M3 compatibility, and E13→E14 optimizer/hash resume.
- No CASIA raw archives are present, so FAST has not been trained on real lines and no dev CER or pilot result is claimed. Full training, ICDAR evaluation, Kaggle packaging, and upload remain outstanding.
- Next tasks: T052–T055, deterministic 12-variant matrix expansion and provenance/result reporting.

## FAST ablation matrix update — 2026-11-25

- T052–T055 are complete and checked in `tasks.md`. `fast_matrix.py` deterministically expands M4/M5/M6 × tau 0–3, gives each variant a unique config/run identity, validates shared M2/M3/split/protocol/seed inputs, and records the optional M6 tau=3 E14 continuation without changing the E13 hash.
- Notebook 05 now supports selection by family, tau variant, run ID, all, or none; optional E13→E14 resume; checksummed run history; and an ablation report table.
- `evaluation/reports.py` compares measured CER only with the matching Table 5/E14 paper reference and reports percentage-point deltas and checkpoint/config/input provenance. Missing jobs remain explicit rows.
- Verification: **112 Chinese tests passed**, compileall passed, notebooks 01–05 validate and compile with clean outputs, and `git diff --check` passed.
- No real CASIA matrix run was possible because raw archives are not mounted. No pilot CER, ICDAR score, Kaggle package, or upload is claimed.
- Next: T056–T061, protocol-aware evaluation, clean source bundle and Kaggle staging. T062 upload remains authorized but requires a usable Kaggle account/network session. Pilot tasks T070–T071 remain gated on CASIA archives.

## Evaluation and Kaggle release update — 2026-11-25

- T056–T063 and T068–T069 are complete. Added protocol-gated line-set evaluation, corpus CER comparison, Notebook 06, Chinese pipeline/pilot README, deterministic source allowlist packaging, accepted Kaggle metadata validation, and extracted-layout integrity/import checks.
- Kaggle CLI profile `nvtd` was verified to use owner slug `nvtd1796`. The source-only Dataset is private at `nvtd1796/fast-chinese-source`, version 2, status `ready`. Version 2 includes the bootstrap fix for Kaggle's nested extracted layout; it supersedes version 1.
- The version 2 download matched the release manifest and all 52 packaged-file hashes. Clean extraction/import/config smoke passed, and the bootstrap source-discovery cell from all six released notebooks passed against the downloaded nested layout. Release record: `dist/kaggle/fast-chinese-source-release.json`; ZIP SHA-256: `8cd2fc98bffc3895fd6a7563afe8bd55109cddb8261894daabead0bd057b5e62`.
- Verification at this checkpoint: **121 Chinese unit tests passed**, `compileall` passed for source/scripts, all six notebooks have clean outputs and compilable code cells, and `git diff --check` passed.
- No raw CASIA archives are present under `data/` in this checkout. Therefore T070–T071 (bounded real-data pilot and acceptance review) remain pending; no real CER, pilot, full training, or ICDAR result is claimed. Optional M7 tasks T064–T067 remain out of this P1/P2 source release.

## Pilot resource checkpoint — 2026-11-26

- Correction: the 14 CASIA raw archives are present under `data/raw/` (about 9.9 GiB). Notebook 01 completed its pilot profile: 20,000 samples (18,000 character + 2,000 line), 4,037 vocabulary entries, 47 SEN writer classes, 2 held-out OCR writers and 92 OCR-dev lines. Archive SHA-256 inventory and frame/feature preview passed.
- Notebook 02 M0 was started locally on CPU, then stopped at the user's request to keep local runs light. It had not reached PCA or written an M0 checkpoint. No M0/M1 CER, neural training, or acceptance decision is claimed.
- Partial progress record: `artifacts/chinese/pilot/pilot_progress.json`. The bounded pilot task T070 and acceptance task T071 remain incomplete; optional M7 tasks T064–T067 remain omitted from the P1/P2 Kaggle release.

## GNT empty-record ingestion fix — 2026-11-26

- The local raw archive `data/raw/HWDB1.2/test/Gnt1.2Test.zip`, member `767-f.gnt`, contains 3,223 valid records followed by 135 complete zero-sized records. The invalid tail starts at byte offset 21,290,101; its last record starts at 21,291,441 and ends at member EOF (21,291,451). The ZIP member reads to EOF successfully.
- The GNT parser remains strict by default. Notebook 01's manifest inventory now records well-framed zero-sized records as `status=excluded`, reports exclusion counts, and continues parsing. Truncated or incorrectly framed records still fail closed. Training manifests and vocabulary exclude rows marked `excluded`.
- Regression coverage passed for parser, extracted GNT, and ZIP-contained GNT inputs (15 focused unit tests total). Notebook 01 JSON/code-cell syntax, package compilation, `git diff --check`, and the 52-file clean-extraction/import smoke passed.
- Updated private Kaggle source Dataset version 6 is `ready`; Notebook 01 kernel version 6 is `complete` and was saved without running. The full Notebook 01 corpus run was not repeated. The post-upload remote download/hash comparison could not run because local DNS could not resolve `api.kaggle.com`; the local release bundle hash is recorded in `dist/kaggle/fast-chinese-source-release.json`.
