# Feature Specification: IAM FWA Style Variants

**Feature Branch**: `[train-ocr/sec-HETR]`

**Created**: 2026-11-27

**Status**: Draft

**Input**: User description: "Create two FWA training variants for IAM English: one using global style and one using local style with Connection 2 and tau=3."

## Clarifications

### Session 2026-11-27

- Q: Which training batch should both FWA variants use? Validation stays at 4. → A: Train batch 16 and validation batch 4, matching the author's IAM FWA script.

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Train with global style (Priority: P1)

As a researcher reproducing FAST on English IAM, I can train the pretrained M3 recognizer with SEN-derived global style so I have a global-only FWA result to compare.

**Why this priority**: This is the baseline adaptation variant and the comparison point for adding local style.

**Independent Test**: Select the global variant, run its preflight and a short training session, and confirm that it produces valid CTC outputs and writes run-specific metrics and checkpoints.

**Acceptance Scenarios**:

1. **Given** compatible M3 and SEN checkpoints and IAM line data, **When** I select global style, **Then** the run uses the temporal mean style representation and does not construct local style features.
2. **Given** a global-style run, **When** it saves training state, **Then** its checkpoint contract identifies the global variant and cannot be resumed as the local variant.

### User Story 2 - Train with Connection 2 global and local style (Priority: P2)

As a researcher, I can train a second FWA variant that transforms global and local style independently, then concatenates them, to compare the added local context against global-only style.

**Why this priority**: It isolates the contribution of local style while retaining the paper's Connection 2 configuration requested for this experiment.

**Independent Test**: Select Connection 2 with τ=3, run its preflight and a short training session, and confirm the local features use h(t−3), h(t), and h(t+3), and that the variant writes a distinct run contract.

**Acceptance Scenarios**:

1. **Given** compatible M3 and SEN checkpoints, **When** I select Connection 2 with τ=3, **Then** global and local features are transformed independently before being concatenated for adaptation.
2. **Given** a Connection 2 run, **When** I inspect its saved configuration, **Then** it records τ=3 and identifies Connection 2 explicitly.

### User Story 3 - Compare reproducible runs (Priority: P3)

As a researcher, I can compare validation and test results from both variants under the same data and training protocol without mixing their checkpoints.

**Why this priority**: A controlled comparison is needed to attribute observed differences to the style variant.

**Independent Test**: Run both variants with the same source checkpoints and training settings; compare their recorded validation CER/WER and evaluate test only after selecting each variant's checkpoint on validation data.

**Acceptance Scenarios**:

1. **Given** both variants use the same IAM splits, source checkpoints, seed, and training settings, **When** I compare their run records, **Then** the selected style variant is the only intended model-method difference.
2. **Given** either variant has not completed checkpoint selection, **When** training or validation is ongoing, **Then** the test split is not used for model selection.

### Edge Cases

- If either source checkpoint is missing or incompatible with the IAM character mapping, the run must stop before training and identify the incompatible input.
- If a checkpoint from the other style variant is selected for resume, the run must reject it instead of continuing with mixed state.
- If local SEN timesteps or adapted recognizer widths are incompatible, preflight must report the shape mismatch before training.
- If the selected style variant is unknown or τ differs from 3 for the local variant, configuration validation must stop before training.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The training workflow MUST offer two selectable English IAM FWA variants: global-only and global plus local Connection 2 with τ=3.
- **FR-002**: The global-only variant MUST derive global style from the temporal mean of SEN features and use it to produce the three recognizer adaptation biases.
- **FR-003**: The Connection 2 variant MUST transform global and local style independently, concatenate the transformed representations, and use them to produce the three recognizer adaptation biases.
- **FR-004**: The Connection 2 local representation MUST use h(t−3), h(t), and h(t+3); positions beyond either sequence boundary MUST repeat the nearest boundary feature.
- **FR-005**: Both variants MUST use the same IAM line-level splits, M3 and SEN source checkpoints, seed, preprocessing, augmentation, optimizer, learning rate, batch sizes, and training budget for a controlled comparison.
- **FR-006**: Both variants MUST use training batch size 16 and validation batch size 4.
- **FR-007**: Both variants MUST record per-epoch training loss and validation loss, CER, and WER, and select their best checkpoint using validation1 CER, with WER as the tie-breaker.
- **FR-008**: The test split MUST remain unused until each variant's checkpoint has been selected using validation data.
- **FR-009**: Each variant MUST save and resume checkpoints under a distinct run identity that records the style variant and its configuration.
- **FR-010**: Each variant MUST support a preflight that checks source checkpoint compatibility, output shapes, finite CTC loss, and finite trainable gradients before full training.
- **FR-011**: The training workflow MUST preserve enough run metadata and epoch metrics to compare the two variants after training.
- **FR-012**: The notebook MUST use both Kaggle GPUs `[0, 1]` through `torch.nn.DataParallel`, preserve global batch sizes 16/4, and verify in preflight that the full train batch is split as 8 samples per GPU.
- **FR-013**: DataParallel outputs MUST be gathered along the batch dimension before being transposed back to CTC `[T,B,C]` order; checkpoints and run manifests MUST record the GPU topology and per-GPU memory.

### Key Entities *(include if feature involves data)*

- **Style variant**: One configured FWA method, including its style inputs, local τ where applicable, and identity used for checkpoint isolation.
- **Source checkpoint**: A pretrained M3 recognizer or SEN model required to initialize an FWA run.
- **IAM line record**: An image, transcript, writer identity, split membership, and usable-status record used for training or evaluation.
- **FWA run record**: A variant-specific training history, validation metrics, configuration, and checkpoints.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Both style variants pass preflight with finite CTC loss, finite gradients for trainable components, and valid output shapes before a full run begins.
- **SC-002**: Each variant produces a separately identifiable best checkpoint and per-epoch history through its configured training budget.
- **SC-003**: The two run records share the same declared data, source checkpoint, and training settings; only the selected style method differs.
- **SC-004**: Test CER and WER are recorded for each variant only after validation-based checkpoint selection is complete.
- **SC-005**: FWA preflight reports both GPUs and verifies the full train batch is distributed as 8 samples per GPU while CTC logits retain shape `[222,16,81]`.

## Assumptions

- The existing English IAM line-level dataset and its established train, validation1, validation2, and test partitions are reused.
- The existing pretrained M3 and SEN checkpoints are the initialization sources for both variants.
- Both variants use the joint FWA training policy from the imported IAM training script; the recognizer, SEN feature encoder, and Bridge are trainable, while the SEN writer classifier does not receive the CTC objective.
- Both variants use the source-script FWA comparison settings: RMSProp at 0.0005, training batch 16, validation batch 4, and up to 400 epochs.
- Multi-GPU is a runtime adaptation: DataParallel uses two selected T4 GPUs while retaining global batch 16 (8 per GPU) and validation batch 4 (2 per GPU). The local BatchNorm batch is therefore 8, which can change statistics relative to the author's single-GPU batch-16 run.
- Connection 2 with τ=3 is a paper-informed choice for this IAM comparison; the paper's τ ablation is reported on CASIA, and the IAM setting is not presented as a published IAM-specific value.
- Linear interpolation is used to align local style outputs to the three adapted feature widths; this is an implementation choice for matching sequence lengths.
