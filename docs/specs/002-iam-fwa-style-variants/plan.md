# Implementation Plan: IAM FWA Style Variants

**Branch**: `[002-iam-fwa-style-variants]` | **Date**: 2026-11-27 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/002-iam-fwa-style-variants/spec.md`

## Summary

Extend the existing standalone IAM FWA notebook with a selectable global-only variant and a global+local Connection 2 variant (`τ=3`). Use the same pretrained M3/SEN checkpoints, IAM splits, train protocol, and validation-based selection for both. Keep each variant's outputs and resume contract isolated. The author IAM code supplies the global Bridge and FWA train settings; the local branch is the paper-based extension that the author IAM code does not implement.

## Technical Context

**Language/Version**: Python 3.12+ project; notebook uses the Kaggle-provided Python runtime.

**Primary Dependencies**: PyTorch, NumPy, Pillow, scikit-image; tqdm is optional and matplotlib is used for history plots. No new dependency is planned.

**Storage**: IAM data and M3/SEN checkpoints are read from Kaggle inputs; run manifests, checkpoints, and epoch history are written under `/kaggle/working/weights/<RUN_NAME>/`.

**Testing**: Static notebook JSON and Python-cell syntax validation, then each variant's notebook smoke/preflight on Kaggle before long training. No separate test suite is configured. Planning does not execute notebook training.

**Target Platform**: Kaggle Notebook with both CUDA devices visible (`GPU_IDS=[0,1]`), using `torch.nn.DataParallel` across the two Tesla T4 GPUs.

**Performance Goals**: Complete a full global-batch-16 preflight for each variant and verify the 8/8 device split before training. The 400-epoch target may span Kaggle sessions and uses existing epoch-boundary resume; throughput improvement must be measured in Kaggle.

**Constraints**: Train batch 16, validation batch 4, RMSProp `0.0005`, CTC sum reduction, seed 42, and up to 400 epochs. Preserve the current IAM data, preprocessing, augmentation, and M3/SEN checkpoint contracts. Keep the final test disabled until validation selection and checkpoint locking.

**Scale/Scope**: One standalone notebook, two selectable style variants, the existing IAM English line-level splits, and two independently named FWA runs. No OCR/SEN retraining or author-repository source changes.

## Constitution Check

The repository constitution file is still an unfilled template, so it defines no project-specific gates. The repository `AGENTS.md` guidance supplies the applicable checks:

- Keep adaptations in the local notebook and leave `external/Fast-Writer-Adaptation/` unchanged.
- Keep paths, seed, and experiment settings explicit; document source-code versus paper choices.
- Select checkpoints on validation data and reserve test data for final evaluation.
- Use existing smoke/preflight paths for the training workflow; no new project-wide test framework is introduced.

**Gate**: PASS. The proposed work is a local extension of the notebook, keeps the two style methods explicit, uses a shared comparison protocol, and isolates variant checkpoints.

## Project Structure

### Documentation (this feature)

```text
specs/002-iam-fwa-style-variants/
├── plan.md
├── research.md
├── data-model.md
├── quickstart.md
└── contracts/
    └── fwa-run-config.md
```

### Source Code (repository root)

```text
notebook/
├── train-fwa.ipynb                 # Add selector and both Bridge paths
└── README.md                       # Document two FWA runs and provenance

specs/001-iam-english-reproduction/
├── contracts/notebook-run-config.md # Synchronize existing FWA config contract
└── quickstart.md                    # Synchronize Kaggle FWA instructions

external/Fast-Writer-Adaptation/    # Read-only reference; do not modify
```

**Structure Decision**: Reuse the existing FWA notebook and add a `STYLE_VARIANT` choice. Run the notebook once per value rather than maintaining two copied notebooks. Derive a distinct run name and contract from the selected value so resume and outputs cannot cross variants. Add a feature-scoped config contract and synchronize existing FWA guidance that currently describes only one variant and batch 20.

## Implementation Approach

1. **Configuration and run isolation**
   - Add `STYLE_VARIANT` values `global` and `connection2_tau3`; reject all other values.
   - Keep `TAU=3` for Connection 2 and mark tau not applicable for global-only in the run contract.
   - Use train batch 16 and validation batch 4; keep the same seed, optimizer, learning rate, data protocol, and epoch target for both runs.
   - Derive a style-specific run name and include style, tau, training settings, dataset fingerprint, and M3/SEN checkpoint hashes in the contract.

2. **Bridge and joint-model paths**
   - Global-only: temporal mean of SEN features `[B,256]` → Bridge `256→256→128` → three independent adapters `128→32` → broadcast biases `[B,32,1,1]`.
   - Connection 2: form local triplets `[h(t−3), h(t), h(t+3)]` (768 dimensions), transform global `256→256→128` and local `768→256→128` independently, concatenate their 128-dimensional outputs, then use three `256→32` adapters. Repeat the nearest boundary feature outside the SEN sequence and linearly align each adapter sequence to CNN widths 1751, 875, and 875.
   - Keep the current M3 injection sites (`b0_c1`, `b1_c1`, `b1_c2`), SEN encoder, and recognizer forward path unchanged apart from selected Bridge output.

3. **Preflight, training, and checkpoint selection**
   - Make preflight verify variant-specific adapter shapes, CTC feasibility and finite loss/gradients; strict save/reload must instantiate the same selected style variant.
   - Wrap the joint model in a batch-first output adapter, then use `DataParallel(device_ids=[0,1])`; gather logits as `[B,T,C]` and transpose to `[T,B,C]` for CTC. Preserve base-model state dict keys for strict checkpoint reload.
   - Require both GPUs, keep global train/validation batch sizes at 16/4 (8/2 per GPU), report observed shards, and record per-GPU peak memory. DataParallel uses per-device BatchNorm batches; note this difference from the single-GPU source run.
   - Preserve joint training of recognizer, SEN feature encoder, and Bridge; the writer classifier remains unused by the CTC style path.
   - Use RMSProp `0.0005`, CTC `reduction="sum"`, up to 400 epochs, per-epoch histories, and validation1 CER selection with WER/earliest-epoch tie breaks.
   - Use batch 4 for validation and final evaluation. Lock the validation-selected checkpoint before enabling test evaluation.

4. **Documentation and verification**
   - Update FWA sections in `notebook/README.md`, `specs/001-iam-english-reproduction/contracts/notebook-run-config.md`, and `specs/001-iam-english-reproduction/quickstart.md` so they no longer imply a single style or batch 20.
   - Validate the notebook JSON and parse its code cells without executing a full training run. On Kaggle, run smoke and full-batch preflight separately for both variants, inspect distinct run contracts and adapter shapes, then train each to its 400-epoch target with matching resumes.

## Complexity Tracking

No constitution violations. The feature changes one notebook and its FWA-specific guidance, adds no dependency or external service, and reuses existing training/checkpoint infrastructure.

## Post-Design Constitution Check

**Gate**: PASS. The design still confines code changes to the local standalone notebook, keeps experiment inputs and run contracts explicit, preserves validation-only checkpoint selection, and adds no test framework or dependency. The external author repository remains a read-only reference.
