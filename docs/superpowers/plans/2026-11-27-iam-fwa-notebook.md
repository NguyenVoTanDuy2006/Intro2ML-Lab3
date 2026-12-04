# IAM FWA Notebook Implementation Plan

> **For agentic workers:** Execute this plan task by task. Keep the notebook self-contained for Kaggle and use focused cells.

**Goal:** Add a dedicated Kaggle notebook that jointly trains the IAM `+HAM + Vis + SEN` FWA recognizer from the existing M3 and SEN checkpoints.

**Architecture:** The notebook loads the already-trained M3 recognizer and SEN encoder, adds global and local style conditioning through three adapter layers, and optimizes the joint recognition objective. It audits IAM inputs, validates checkpoint metadata and shapes, selects the best checkpoint on validation1 CER, and never uses test data for model selection.

**Tech Stack:** Python, PyTorch, NumPy, Pillow, scikit-image, Jupyter.

**Spec:** `specs/001-iam-english-reproduction/spec.md` plus the paper's HETR method and IAM implementation in `external/Fast-Writer-Adaptation/`.

## Global Constraints

- Use IAM train and validation1 for fitting and checkpoint selection; run test only after the checkpoint is locked.
- Load M3 (`+HAM + Vis`) and SEN checkpoints; M1/M2 are not FWA inputs.
- Prefer values explicitly reported by the paper. Where absent, use the IAM code's value and record provenance.
- Use a global and local style representation from the paper. Use `tau=3` as a clearly labeled reproduction choice because IAM does not report its own tau.
- Keep the notebook self-contained and Kaggle-ready; do not rely on an installed project package.
- Run FWA on both Kaggle GPUs `[0,1]` with `torch.nn.DataParallel`, keeping global train/validation batches at 16/4 and checking an 8/8 train-batch split.
- Do not run full training during implementation.

## Review Focus

- M3 checkpoint variant or alphabet mismatch — reject before training.
- SEN checkpoint architecture or writer-map mismatch — reject before training.
- CTC target longer than model output — fail during preflight with sample IDs.
- Local style alignment at the three adapted CNN widths — inspect output shapes before training.
- Kaggle session timeout during epoch — save resumable optimizer, RNG, sampler and history state.
- DataParallel output axis — gather batch-first logits, then restore CTC `[T,B,C]` before loss/decoding.
- Multi-GPU BatchNorm — record local batch 8/device and measure actual epoch time in Kaggle before claiming a speedup.

---

### Task 1: Record the FWA scope and configuration provenance

**Files:**
- Modify: `specs/001-iam-english-reproduction/spec.md`
- Modify: `specs/001-iam-english-reproduction/tasks.md`

- [ ] Replace the former “joint training out of scope” statements with the FWA stage scope.
- [ ] Record paper-derived settings, code-derived settings, and explicit reproduction choices, including `tau=3` and style-time alignment.
- [ ] Record the checkpoint contract: pretrained M3 `+HAM + Vis` plus a compatible SEN checkpoint.

### Task 2: Build the standalone FWA notebook

**Files:**
- Create: `notebook/train-fwa.ipynb`
- Modify: `notebook/README.md`

- [ ] Use the presentation pattern from `notebook/train-senocr.ipynb`, while defining FWA-specific settings from paper/code provenance.
- [ ] Add a compact configuration cell for IAM root, M3 checkpoint, SEN checkpoint, run name, epochs, batch, optimizer, and resume paths.
- [ ] Implement IAM split audit, the paper's IAM preprocessing/augmentation, writer mapping, and validation1-only checkpoint selection.
- [ ] Load checkpoint formats produced by the current OCR and SEN notebooks and verify their metadata, variant, tensor keys, writer map, and image contract.
- [ ] Implement SEN temporal features, global/local style transformations, three adapter biases, and the M3 recognizer forward path.
- [ ] Train with CTC, preserve resumable checkpoint state, show progress and resources, and save best/last/history artifacts.
- [ ] Add an opt-in final test step that requires a locked best checkpoint.

### Task 3: Validate notebook structure and checkpoint interfaces

**Files:**
- Validate: `notebook/train-fwa.ipynb`

- [ ] Parse notebook JSON and validate nbformat.
- [ ] Parse each code cell for Python syntax without launching training.
- [ ] Compare the required OCR/SEN checkpoint keys and parameter shapes to their producer notebooks.
- [ ] Report that full Kaggle training remains unrun and requires the two checkpoint files as notebook inputs.
