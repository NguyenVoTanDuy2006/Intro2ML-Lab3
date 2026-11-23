# FAST English IAM notebooks

These notebooks are standalone Kaggle workflows for the English IAM part of FAST. `train-ocr.ipynb` runs one OCR variant per run (`M1`, `M2`, or `M3`); `train-sen.ipynb` trains the independent writer classifier. Joint FWA/M4 training is outside this phase.

## Source and adaptations

The reference checkout is `external/Fast-Writer-Adaptation/`, audited at commit `5e868b55eafb7acdfef915b995ffb827fc5b03bd`. The author files used as references are:

- `model/model.py`: OCR HETR topology, HAM placement and SEN/WID feature layout. The IAM alphabet/order is taken from the author dataset loader.
- `configure/IAM_dataset.py`: IAM split and writer metadata.
- `configure/Preprocessing.py`: grayscale normalization, aspect-ratio resize/padding, and rotation/shear transform behavior.
- `train_CTC_HAM_Vis_Contex.py` and `train_WID.py`: published IAM run settings and loss behavior.
- Existing `notebook/train-senocr.ipynb`: Kaggle path discovery, strict IAM audit, atomic checkpoints, resumable batch sampler, history logging and session budget handling.

The legacy author train scripts are not imported because the local audit found data-collation, output-directory and adaptation-validation issues. The notebooks adapt the reference while leaving the checkout unchanged. Project choices include OCR ablation switches, the SEN four-convolution topology without BatchNorm, seed 42, checkpoint metric tie-breaks, and the SEN holdout writer filter. The no-BatchNorm choice differs from current upstream WIDNN calls, which pass `batch_norm=True` to ConvBlock; the notebook documents this as an explicit adaptation, not as upstream behavior.

## Kaggle workflow

1. Attach an extracted IAM input with `lines/`, `lines.txt`, `forms.txt`, and the repository split lists. Set `IAM_ROOT` explicitly if automatic discovery finds zero or multiple valid roots.
2. Run with GPU enabled. OCR defaults to GPU 0 with global batch 20. SEN expects two visible T4 devices and global batch 64, split 32 per GPU.
3. Keep `MODE="smoke"` for the tiny pipeline check, then use `MODE="preflight"` for one full paper-sized batch. Change to `MODE="train"` only after the model/data/checkpoint checks pass.
4. Training checkpoints go under `/kaggle/working/weights/<RUN_NAME>/train/<TASK>/<VARIANT>/` (`SEN` is the SEN variant). Smoke and preflight outputs use their own mode directories. `last.pt` is written after each completed epoch; the loop stops between epochs when the session time budget is reached. OCR also stops after 60 consecutive epochs without a lower validation CER; the counter is saved and restored on resume. The 400-epoch target remains the maximum, and `best.pt` tracks the selected validation checkpoint. For a new Kaggle session, attach the prior Kaggle output as an Input, then set `RESUME="auto"` or give its compatible `last.pt` path.
5. `history.json` stores per-epoch training and validation loss, OCR validation CER/WER or SEN holdout top-1 accuracy, elapsed time and peak GPU memory by device. The OCR CTC objective used for each optimizer update is the batch sum; the logged epoch loss is normalized by the number of samples. Use the stored numbers to draw plots later; the notebooks do not save plot images.

The notebooks do not install or replace Kaggle's CUDA-enabled PyTorch. They print and record Python, PyTorch, CUDA, NumPy, Pillow, scikit-image and GPU versions for each run. `last.pt` stores model, optimizer, epoch, history, RNG states and the immutable run contract; resume rejects a mismatch in the contract. Do not commit IAM images, weights, or Kaggle output artifacts.

## Scope and reporting

M1/M2/M3 report validation1 and final test CER/WER after checkpoint selection. Final OCR test evaluation may follow either 400 epochs or an early stop, and remains opt-in. SEN selects on the filtered holdout carved from IAM train; IAM validation1/test are not writer-ID selection sets. Compare OCR test results with the first three Table 6 rows as reference values. This scope does not reproduce the `+SEN` adaptation row or full Table 6.
