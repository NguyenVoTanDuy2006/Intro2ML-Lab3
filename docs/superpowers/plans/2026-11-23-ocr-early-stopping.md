# OCR Early Stopping Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add CER-based early stopping with patience 60 to the OCR training notebook while preserving best-checkpoint selection and resume from the existing epoch-175 checkpoint.

**Architecture:** Keep the training loop in the self-contained OCR notebook. Persist the early-stopping policy and stale-epoch count with each `last.pt`, derive the count from legacy history when absent, and record stop status in `history.json` and `run_manifest.json`. The 400-epoch target remains the hard maximum.

**Tech Stack:** Python 3.12+, Jupyter notebook JSON, PyTorch, NumPy.

**Spec:** [2026-11-23-ocr-early-stopping-design.md](../specs/2026-11-23-ocr-early-stopping-design.md)

## Global Constraints

- Early stopping monitors validation CER, uses patience 60, and has `min_delta = 0`.
- `best.pt` remains selected by minimum validation CER, then WER, then earliest epoch.
- Resume from the latest completed `last.pt`; do not restart from `best.pt`.
- Preserve the existing data, architecture, optimizer, batch, augmentation, and 400-epoch maximum.
- SEN notebook behavior remains unchanged.
- Test evaluation stays opt-in and uses `best.pt` after either 400 epochs or a recorded early stop.

## Review Focus

- **Off-by-one patience:** stopping occurs after exactly 60 completed validation epochs without a strict CER reduction; inspect threshold logic in the training-loop task.
- **Legacy checkpoint at epoch 175:** old contracts lack early-stop metadata; accept only when all existing data/model/training contract fields match, then derive stale count from history (currently 26).
- **Resume after early stop:** a checkpoint already marked stopped must not silently resume training; verify the loop guard and final-test path.
- **WER-only tie:** lower WER at equal CER must not reset the CER patience counter, though existing `best.pt` tie-breaking remains intact.
- **Test gating:** allow final test after early stopping and after epoch 400, while keeping it locked during an ordinary time-budget pause.

---

### Task 1: Restore the OCR notebook and add resumable early-stop state

**Files:**
- Modify: `notebook/train-ocr.ipynb`

**Interfaces:**
- Consumes: existing `contract()`, `history.json`, `last.pt`, and `best.pt` formats.
- Produces: OCR config constants `EARLY_STOPPING_PATIENCE = 60` and `EARLY_STOPPING_MIN_DELTA = 0.0`; a helper to derive stale epochs from validation CER history; backward-compatible resume checks that accept the current legacy checkpoint only when all prior semantic contract fields match.

- [x] Restore `notebook/train-ocr.ipynb` from the current branch commit, preserving unrelated workspace state.
- [x] Add the early-stopping settings and record them in the run manifest/checkpoint state.
- [x] On legacy resume, derive stale count from the last strict running CER minimum; on new resume, restore the saved counter and stop state.
- [x] Preserve `run_id` across the legacy-to-new checkpoint transition.
- [x] Inspect the resulting notebook cell source and contract migration paths.

### Task 2: Stop the loop and unlock final evaluation only after completion

**Files:**
- Modify: `notebook/train-ocr.ipynb`

**Interfaces:**
- Consumes: Task 1 early-stop configuration and restored state.
- Produces: per-epoch CER patience updates, stop metadata, and a completion condition used by optional final test evaluation.

- [x] Reset patience only on a strict validation CER reduction; increment it otherwise, including WER-only ties.
- [x] Save `best.pt`, `last.pt`, and `history.json` before exiting when stale epochs reach 60.
- [x] Record whether and why training stopped early in the epoch history and final run manifest.
- [x] Prevent resume from restarting a run already marked early-stopped.
- [x] Permit opt-in final test after 400 epochs or early stopping; keep it locked during an ordinary time-budget pause.
- [x] Inspect the loop ordering to confirm the stop epoch is checkpointed before exit.

### Task 3: Validate notebook structure and resume metadata paths

**Files:**
- Modify: `notebook/train-ocr.ipynb`

**Interfaces:**
- Consumes: completed notebook from Tasks 1–2.
- Produces: structurally valid notebook with parseable Python code cells and documented early-stop settings.

- [x] Parse the notebook as JSON and parse each code cell with Python AST without running model training.
- [x] Review the existing epoch-175 history path: last CER improvement at epoch 149 gives 26 stale epochs; resume must start at epoch 176.
- [x] Confirm from the code path that no test result is produced unless final-test mode is explicitly enabled.
