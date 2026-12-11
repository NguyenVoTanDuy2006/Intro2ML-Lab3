# Research: IAM OCR Benchmark

**Date**: 2026-12-02  
**Scope**: Resolve architecture, checkpoint, data, metric, and run-mode decisions for the five-model evaluation notebook.

## Decision 1: Dispatch each checkpoint to its trained architecture

**Decision**: Use the model definitions already present in the training notebooks as the source of truth. Construct M1/M2/M3 as `OCRModel(classes=81, ...)` with the exact trained flags; construct M4-global and M4-local as `FWAJointModel` with matching `STYLE_VARIANT` and `TAU`.

**Rationale**:

- `notebook/train-ocr.ipynb`, code cell 9, uses one OCR class with feature flags. M1 maps to `use_ham=False, use_visual_context=False`; M2 to `True, False`; M3 to `True, True`.
- Those flags alter module/state layout: HAM instantiates SE layers, and visual/context fusion changes the classifier input from 512 to 1024. Strict-loading all OCR weights into one arbitrary flag combination would fail or misrepresent a checkpoint.
- `notebook/train-fwa.ipynb`, code cell 9, defines a different `FWAJointModel` containing the M3 recognizer, SEN encoder, and style Bridge. Global and Connection 2/τ=3 have different Bridge parameters and adapter input dimensions. M4 must therefore use the joint forward path, not call the recognizer alone.
- The source notebook contracts expect CTC logits `[222,B,81]`; FWA's saved model state is the joint model state.

**Alternatives considered**: Reuse only the M3 recognizer for M4; instantiate one OCR flag combination for all OCR variants; load state dictionaries non-strictly. Rejected because these would omit the trained FWA style path, omit/introduce HAM parameters, or hide classifier/state-dict mismatches.

## Decision 2: Gate test access behind checkpoint and architecture preflight

**Decision**: Resolve the five selected checkpoint paths explicitly, validate each contract, instantiate one matching model at a time, strict-load it, then preflight it with synthetic input `[16,1,124,1751]`. Build/read the IAM test loader only after all five preflights pass.

**Rationale**:

- OCR checkpoints record variant flags and alphabet in their run contract/manifest. FWA checkpoints record style, source checkpoint hashes, and the joint architecture contract. These fields are available for variant checks.
- Synthetic input verifies each forward path and avoids touching the test split before checkpoint validation.
- Evaluating models sequentially bounds memory use and avoids retaining five activations or GPU replicas at once.

**Alternatives considered**: Load test data first and discover incompatible models during evaluation; try to repair state dictionaries by stripping prefixes or ignoring missing keys. Rejected because these approaches leak test access into debugging and can yield plausible but invalid comparisons.

## Decision 3: Use a single shared IAM test and metric path

**Decision**: Re-audit the attached IAM split at runtime and evaluate the same usable line IDs and references for every model. Reuse the same image preprocessing and alphabet as OCR/FWA training, disable augmentation, use greedy CTC decoding with blank index 0, and calculate corpus-level CER/WER from summed edit counts.

**Rationale**:

- `docs/PAPER_CODE_AUDIT.md` records 1,480 usable `ok` test lines from the source IAM split. This count is an expectation only; the notebook verifies the current split and fingerprint before evaluation.
- The source OCR notebook decodes by collapsing repeats and removing blank 0. FWA uses the same rule and the shared alphabet with 81 output classes.
- Existing OCR/FWA helpers differ slightly in word splitting (`split(" ")` versus `split()`). The benchmark should use one whitespace-tokenization rule for all variants and preserve the exact reference strings in prediction artifacts so the word metric can be recomputed.

**Alternatives considered**: Use each training notebook's metric helper independently; select the checkpoint with lowest test CER. Rejected because helper differences can produce inconsistent WER and test-based checkpoint choice is prohibited.

## Decision 4: Accuracy inference on two T4 GPUs

**Decision**: Preserve `torch.nn.DataParallel`, global batch 16, GPU IDs `[0,1]` and one accuracy pass per model. Stage preprocessed test batches on CPU and transfer one batch per forward. Remove timing, warm-up and repeated measurement requirements.

**Rationale**: The revised spec FR-014 retains the target topology and the user only needs CER/WER. The current notebook already implements one accuracy pass with CPU-staged inputs. Batch-first replica outputs preserve DataParallel's batch-axis gather. `eval()` fixes BatchNorm evaluation behavior; retain `torch.no_grad()` because the existing DP recurrent path previously encountered an inference-tensor mutation problem with `inference_mode()`.

**Alternatives considered**: Restore repeated timing passes; preload all test images on GPU; introduce DDP for this mode change. These add work or memory/backend changes outside the revised accuracy requirement. Synthetic preflight checks actual GPU shards; full GPU acceptance remains pending.

## Decision 5: Preserve selected-checkpoint provenance and all per-line predictions

**Decision**: Store each model's variant, checkpoint path/source, selected epoch, SHA-256, run contract, dataset fingerprint and runtime configuration in the result manifest. Store reference and all five hypotheses keyed by line ID; calculate aggregate metrics from these saved predictions.

**Rationale**: The benchmark must be auditable and reproducible without another inference run; per-line records also permit later error analysis and plot generation.

**Alternatives considered**: Save only aggregate CER/WER. Rejected because it prevents recomputation, diagnosis of incomplete evaluation, and later paired error analysis.

## Decision 6: Two explicit modes with a shared preflight gate

**Decision**: Expose `MODE = "preflight"` in the configuration cell, accepting exactly `preflight` and `benchmark`. Branch after runtime/checkpoint validation and all five synthetic checks, before any IAM discovery or audit. `benchmark` repeats all checks on every invocation.

**Rationale**: The revised spec FR-017 selects option B. Inspection of notebook code cell 11 shows `find_iam_root(IAM_ROOT)` directly follows `all_models_preflighted`, making an early return sufficient. Training notebooks already expose a `MODE` selector. Default preflight makes the initial execution a readiness check; it is a design default, not an extra user clarification.

**Alternatives considered**: Separate copied orchestrators; cache an earlier preflight; retain a single automatic flow. Shared orchestration avoids divergent checks, while repeated validation catches changed checkpoint or runtime inputs. Smoke and train modes are outside the selected scope.

## Decision 7: Separate readiness completion from accuracy completion

**Decision**: Save `preflight_report.json` with all five synthetic reports and a `run_manifest.json` ending in `preflight_passed` for successful preflight. Save mode in reports/returns/failures. Reserve `complete` and the two metric CSVs for a full benchmark. Allocate a fresh run identity at entry and reject nonempty explicit output IDs.

**Rationale**: Current configuration creates run identity once; rerunning the entry cell could reuse earlier artifacts. A readiness report must not look like an accuracy result, and benchmark must not erase an earlier preflight run. Existing guarded error handling can be reused with fresh diagnostic state.

**Alternatives considered**: Use `complete` for both modes, or overwrite the same directory after switching modes. Both make downstream interpretation or rerun ownership ambiguous.

## Decision 8: Use the reorganized checkpoint dataset as input

**Decision**: Keep `nvtd1796/iam-fast-fwa-checkpoints` v13 and the existing pinned best-checkpoint epochs/hashes. M1–M3 use `metadata.json` and `best_selection.json`; M1 completion is attested by its pinned `last.pt`, M2/M3 by run manifests. Both M4 locks are embedded under `checkpoint_lock` in their run manifests.

**Rationale**: Current dataset and notebook validation use these files. M1 has no separate run manifest and the published bundle has no requirement for standalone M4 lock files. `SEN/` is a peer folder for provenance; M4 inference loads its joint checkpoint containing SEN and Bridge weights.

**Alternatives considered**: Require standalone lock/manifest files for every variant, choose the newest weight, or load separate SEN weights over M4. Those assumptions conflict with the reorganized artifacts or the locked joint state.

## References

- Revised [spec.md](spec.md), 2026-12-02 clarification, FR-014 and FR-017.
- Current `notebook/benchmark-iam-ocr.ipynb`, configuration cell 2, checkpoint/preflight cell 6, CPU batch cell 8, evaluation cell 10 and orchestration cell 11.
- Local OCR/FWA architecture references: `notebook/train-ocr.ipynb` and `notebook/train-fwa.ipynb`; completed DDP worker definitions were previously compared with benchmark definitions.
- Checkpoint evidence: `nvtd1796/iam-fast-fwa-checkpoints` v13, `checkpoint_index.json`, variant metadata/selection records and M4 embedded locks.
- IAM filtered counts and source caveats: `docs/PAPER_CODE_AUDIT.md`.

No unresolved technical-context questions remain for this mode change. This planning pass inspects code and evidence; it does not execute GPU inference or verify a Kaggle run.
