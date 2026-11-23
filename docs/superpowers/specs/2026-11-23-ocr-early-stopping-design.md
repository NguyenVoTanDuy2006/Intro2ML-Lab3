# OCR Early Stopping Design

## Intent

Add optional early stopping to `notebook/train-ocr.ipynb` so OCR runs stop after sustained lack of validation improvement, while retaining the best validation checkpoint. This is an explicit addition to the paper's fixed 400-epoch protocol; 400 remains the maximum epoch count.

## Chosen approach

- Monitor validation CER, matching the primary `best.pt` selection metric.
- Use patience 60 and `min_delta = 0`: any strict CER improvement resets the counter; WER-only improvement does not.
- Save the early-stopping counter and stop reason in `last.pt` and run metadata after each completed epoch. Resume restores the counter; for existing checkpoints without that field, derive it from `history.json`.
- Keep saving `best.pt` by validation CER, with WER and earlier epoch as tie-breakers. If early stopping ends the run before epoch 400, allow the existing opt-in final test to evaluate `best.pt`.
- Preserve compatibility with the current M1 checkpoint at epoch 175 when all data/model/training contract fields match; reject other contract mismatches.

## Alternatives considered

- Validation loss with a shorter patience: it is not the checkpoint selection metric and has already risen while CER continued to improve in this run.
- CER with patience 20–30: faster to stop, but the observed M1 run had a 59-epoch gap between CER improvements, so this could stop before later gains.
- No early stopping: preserves the paper's fixed schedule exactly but does not meet the requested behavior.

## Constraints and non-goals

- This change applies to OCR only; SEN behavior remains unchanged.
- It does not change optimizer, learning rate, loss, batch size, augmentation, or the best-checkpoint selection rule.
- Early stopping is an implementation deviation from the paper and must be recorded in the run manifest and experiment report.
- The tracked OCR notebook is currently marked deleted in the working tree; implementation must restore its committed version before editing.
