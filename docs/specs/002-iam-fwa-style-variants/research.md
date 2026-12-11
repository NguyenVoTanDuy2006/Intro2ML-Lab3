# Research: IAM FWA Style Variants

**Date**: 2026-11-27  
**Scope**: Resolve training, style-bridge, and notebook integration choices for the two requested IAM FWA variants.

## Decisions

### 1. Use one notebook with an explicit style selector

**Decision**: Keep `notebook/train-fwa.ipynb` as the single entry point. Run it once with `STYLE_VARIANT="global"` and once with `STYLE_VARIANT="connection2_tau3"`.

**Rationale**: The two runs share dataset loading, M3/SEN initialization, CTC training, checkpointing, validation, and final-test isolation. A selector avoids copied training flows and permits one contract to verify that the variants use the same protocol. Deriving a distinct run identity per selector prevents resume state from crossing methods.

**Alternatives considered**: Two notebook copies would duplicate common code and could drift. A single run with both Bridge outputs trained at once would not provide independent comparisons.

### 2. Keep the author-code global Bridge for the global-only variant

**Decision**: Use the source IAM Bridge dimensions for the global path: temporal mean of the 256D SEN sequence, two linear transforms `256→256→128` with ReLU, and three independent `128→32` adapters broadcast as `[B,32,1,1]`.

**Rationale**: `external/Fast-Writer-Adaptation/model/model.py` defines this path, and `train_FWA.py` passes the global feature vector into it. This establishes the global-only comparison directly from the IAM code.

**Alternatives considered**: Changing Bridge dimensions would make the global result harder to compare with the author implementation and is unnecessary for selecting between global-only and Connection 2.

### 3. Implement local style as paper Connection 2 with τ=3

**Decision**: Build local input from `[h(t−3), h(t), h(t+3)]`, independently transform global `256→256→128` and local `768→256→128`, concatenate the two 128D outputs, and project through three `256→32` adapters. Replicate boundary features and linearly align adapter outputs to recognizer widths.

**Rationale**: The paper describes Connection 2 as transforming global and local style independently before concatenation. Its Table 5 reports τ=3 as the best tested choice on CASIA. The IAM repository's published Bridge only implements global style, so this is a paper-based extension rather than a claim that upstream IAM code has local style. The current notebook already contains this local path and tensor alignment.

**Alternatives considered**: Connection 1 concatenates raw global and local features before transformation and does not match the user's explicit choice. Omitting local style would not meet the request. A different τ would contradict the requested setting.

### 4. Follow the author's FWA batch protocol

**Decision**: Use training batch 16 and validation batch 4 for both variants.

**Rationale**: `external/Fast-Writer-Adaptation/train_FWA.py` sets these values. The paper's IAM OCR section gives batch 20 for recognition training but does not override the specific FWA script's batch 16. The user selected the source-script choice during clarification.

**Alternatives considered**: Batch 20 would follow the OCR training configuration but would differ from the author's joint FWA script. It is not selected for this FWA comparison.

### 5. Retain the existing standalone notebook's joint training and validation protocol

**Decision**: Keep the notebook's custom dataset/preprocessing, CTC implementation, strict checkpoint loading, run contract, resume, epoch history, and validation-based checkpoint lock. Jointly optimize M3 recognizer, SEN feature encoder, and Bridge with RMSProp `0.0005`, CTC sum reduction, seed 42, and up to 400 epochs. Keep test opt-in after validation selection.

**Rationale**: This preserves shared behavior between variants and the notebook's stronger reproducibility controls. The source script includes all three networks in the optimizer, calls them in training mode, uses `CTCLoss(reduction='sum')`, and trains for 400 epochs at LR 0.0005. The writer classifier is bypassed by the `ADA=True` style-feature path and receives no CTC gradient.

**Alternatives considered**: Importing `train_FWA.py` unchanged would reintroduce placeholder checkpoint paths, legacy data-collate concerns, and a validation metric indexing bug that compares every sample against `transcr[0]` in multi-item batches. Replacing the notebook's validated loading and run lifecycle is not required for adding the style selector.

### 6. Preserve the current SEN checkpoint family and its compatibility checks

**Decision**: Use the existing `train-sen.ipynb` checkpoint expected by the current FWA notebook, with strict state loading and its existing metadata/shape checks. Do not replace it with the author's separate WIDNN definition in this feature.

**Rationale**: The current FWA notebook defines the SEN encoder to match the group's independent SEN training notebook. The author repository's WIDNN module is a different code path; silently substituting it would require a different checkpoint and would change the experiment beyond the requested Bridge comparison.

**Alternatives considered**: Rebuilding the exact upstream WIDNN would require a separate SEN checkpoint and a changed model contract. That is a distinct reproduction task, not a style-variant switch.

## Verified Existing Behavior and Integration Points

- The current notebook is already a global+local implementation with τ=3; its `StyleBridge` independently maps global and local style to 128D, concatenates them, then produces three 32-channel time-varying biases.
- The current FWA notebook uses `BATCH_SIZE=20` for both training and validation. The new config must separate training batch 16 from validation batch 4.
- The current `run_contract()` describes only the global+local path. It must store the selected style and conditional tau/dimensions. `resolve_resume()` already requires exact contract equality and scopes search by `RUN_NAME`.
- The current preflight assumes every adapter has a time axis matching target widths; global-only outputs instead broadcast from width 1. Shape validation and strict roundtrip construction must branch by selected variant.
- The recognizer accepts adaptation biases at `b0_c1`, `b1_c1`, and `b1_c2`; their channel widths are 32. With 124×1751 input, the three widths are 1751, 875, and 875.
- Existing training history, best-checkpoint selection, checkpoint locking, final test flow, and plot cells are keyed from `RUN_NAME`; they can remain shared when run names are variant-specific.

## Sources

- `external/Fast-Writer-Adaptation/train_FWA.py`: FWA batch 16, validation batch 4, RMSProp LR 0.0005, 400 epochs, CTC sum, joint optimizer, and data-loader setup.
- `external/Fast-Writer-Adaptation/model/model.py`: `WIDNN` style output and global `Bridge` dimensions and adapter layers.
- `docs/PAPER_CODE_AUDIT.md`: author-code limitations, paper/code distinction, and known FWA validation/collate risks.
- `notebook/train-fwa.ipynb`: current local implementation, checkpoint lifecycle, strict preflight, contracts, and adaptation points.
- `specs/001-iam-english-reproduction/contracts/notebook-run-config.md`: existing cross-notebook configuration contract that currently records batch 20 and a single Connection 2 FWA path.

## Remaining Unknowns

None block this plan. The IAM-specific value τ=3 is explicitly a reproduction choice based on the paper's CASIA table, not a published IAM setting. Kaggle runtime fit must be confirmed separately by preflight before full training.
