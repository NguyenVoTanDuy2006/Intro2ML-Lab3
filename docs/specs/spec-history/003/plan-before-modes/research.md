# Research: IAM OCR Benchmark

**Date**: 2026-11-29  
**Scope**: Resolve architecture, checkpoint, data, metric, and timing decisions for the five-model evaluation notebook.

## Decision 1: Dispatch each checkpoint to its trained architecture

**Decision**: Use the model definitions already present in the training notebooks as the source of truth. Construct M1/M2/M3 as `OCRModel(classes=81, ...)` with the exact trained flags; construct M4-global and M4-local as `FWAJointModel` with matching `STYLE_VARIANT` and `TAU`.

**Rationale**:

- `notebook/train-ocr.ipynb`, code cell 9, uses one OCR class with feature flags. M1 maps to `use_ham=False, use_visual_context=False`; M2 to `True, False`; M3 to `True, True`.
- Those flags alter module/state layout: HAM instantiates SE layers, and visual/context fusion changes the classifier input from 512 to 1024. Strict-loading all OCR weights into one arbitrary flag combination would fail or misrepresent a checkpoint.
- `notebook/train-fwa.ipynb`, code cell 9, defines a different `FWAJointModel` containing the M3 recognizer, SEN encoder, and style Bridge. Global and Connection 2/τ=3 have different Bridge parameters and adapter input dimensions. M4 must therefore use the joint forward path, not call the recognizer alone.
- The source notebook contracts expect CTC logits `[222,B,81]`; FWA's saved model state is the joint model state.

**Alternatives considered**: Reuse only the M3 recognizer for M4; instantiate one OCR flag combination for all OCR variants; load state dictionaries non-strictly. Rejected because these would omit the trained FWA style path, omit/introduce HAM parameters, or hide classifier/state-dict mismatches.

## Decision 2: Gate test access behind checkpoint and architecture preflight

**Decision**: Resolve the five selected checkpoint paths explicitly, validate each contract, instantiate one matching model at a time, strict-load it, then preflight it with synthetic input `[1,1,124,1751]`. Build/read the IAM test loader only after all five preflights pass.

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

## Decision 4: Measure inference speed on the user's two-T4 Kaggle setup

**Decision**: Use both T4 GPUs for every model with `torch.nn.DataParallel`, global batch size 16 (8 samples per GPU), 10 warm-up batches, and 3 full measured passes. Report median pass time, latency per line, and throughput. Exclude image reading/preprocessing from model-forward time, synchronize both GPUs around measured intervals, and include DataParallel scatter/gather overhead in the reported end-to-end forward time.

**Rationale**:

- The user's Kaggle environment and training setup use two T4 GPUs. The benchmark should report results for that target topology rather than assume that one GPU best represents the user's run environment.
- PyTorch `DataParallel` chunks inputs along the batch dimension and gathers outputs along its configured dimension. Each model must return batch-first `[B,T,C]` from its per-GPU wrapper so time-first CTC logits `[T,B,C]` gather correctly; after gather, transpose back to `[T,B,C]` for decoding. Preflight confirms a 16-image batch is split 8/8.
- CUDA operations are asynchronous; the official PyTorch CUDA semantics documentation recommends synchronization or CUDA events for accurate timing.
- The benchmark uses `model.eval()` plus `torch.no_grad()`. In this project's two-GPU DataParallel LSTM path, `torch.inference_mode()` caused cuDNN `flatten_parameters()` to attempt an in-place update on an inference tensor in a replica. `no_grad()` disables gradient tracking without creating inference tensors and avoids that observed runtime failure; `eval()` remains necessary for BatchNorm behavior.
- Two GPUs do not guarantee higher throughput for every variant at this workload; report measured T4×2 results and do not characterize them as necessarily faster than single-GPU inference.

**Alternatives considered**: Use one T4 to isolate architecture cost; time host wall-clock calls without synchronization; include image file I/O and preprocessing in model time. The single-GPU choice was replaced to match the user's target Kaggle setup. Unsynchronized timing and data-pipeline time remain excluded because they distort model-forward measurements.

## Decision 5: Preserve selected-checkpoint provenance and all per-line predictions

**Decision**: Store each model's variant, checkpoint path/source, selected epoch, SHA-256, run contract, dataset fingerprint and runtime configuration in the result manifest. Store reference and all five hypotheses keyed by line ID; calculate aggregate metrics from these saved predictions.

**Rationale**: The benchmark must be auditable and reproducible without another inference run; per-line records also permit later error analysis and plot generation.

**Alternatives considered**: Save only aggregate CER/WER. Rejected because it prevents recomputation, diagnosis of incomplete evaluation, and later paired error analysis.

## References

- Local OCR model and checkpoint contract: `notebook/train-ocr.ipynb` (model definitions, decoding, contract, manifest and checkpoint save/load cells).
- Local FWA/SEN/Bridge model and checkpoint contract: `notebook/train-fwa.ipynb` (model definitions, strict source loads, CTC decoder, run contract and locked-test evaluation).
- IAM filtered split counts and source/repository caveats: `docs/PAPER_CODE_AUDIT.md`.
- [PyTorch CUDA semantics: accurate timing and synchronization](https://docs.pytorch.org/docs/stable/notes/cuda.html).
- [PyTorch `DataParallel`: batch-dimension scatter and output gathering](https://docs.pytorch.org/docs/main/generated/torch.nn.DataParallel.html).
- [PyTorch FAQ: sequence-first output and DataParallel batch dimension](https://docs.pytorch.org/docs/stable/notes/faq.html).
- [PyTorch `inference_mode`](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html).
