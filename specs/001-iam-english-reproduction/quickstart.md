# Quickstart: validate and run the IAM notebooks

This guide describes the implemented notebook workflow. Notebook code has been created, but Kaggle smoke/preflight and 400-epoch runs still need to be executed there.

## Prerequisites

1. Use Kaggle Notebooks and attach the IAM data containing `lines.txt`, forms/writer metadata, the four OCR split lists, the SEN train/holdout lists and line images. Do not rely on files outside the attached input unless `IAM_ROOT` explicitly points to them.
2. Select a GPU accelerator. For SEN reproduction, select T4x2 and verify the session exposes two NVIDIA T4 devices. Kaggle reports two 16 GB GPUs for this option, but actual accelerator availability and quota are runtime-dependent.
3. Keep Kaggle's bundled CUDA-enabled PyTorch. Record the runtime versions in the run output. Follow [notebook-run-config.md](contracts/notebook-run-config.md) for immutable settings and the required preflight record.

## Validate the OCR notebook

1. Open `notebook/train-ocr.ipynb`; select `MODE="smoke"`, `VARIANT="M1"`, and the audited IAM input. Run all cells. Expected: split audit and tensor loading pass, a tiny train/validation step completes, model output is `[222,B,81]`, and the smoke checkpoint strict-loads. This is a pipeline check only.
2. Select `MODE="preflight"` and run one full batch of 20 through forward/backward/update. Verify finite CTC loss and gradients, target/time alignment, VRAM use and strict checkpoint reload. The model manifest must show M1 with HAM and fusion disabled.
3. Repeat smoke/manifest/preflight for M2 and M3. Verify only the intended switches differ and classifier input is 512 for M1/M2 and 1024 for M3.
4. Only after all three pass, set `MODE="train"`, `TARGET_EPOCHS=400`, `BATCH_SIZE=20`, `LEARNING_RATE=5e-4`, `SEED=42`; train each variant under a distinct `RUN_NAME`. OCR early stopping monitors validation1 CER with patience 60 and `min_delta=0`; resume restores its counter from `last.pt` (or derives it from legacy `history.json`).
5. Select each OCR checkpoint on validation1 CER (WER tie-break, earlier epoch if tied). The final test remains opt-in and can run after 400 epochs or an early stop. Record CER/WER and compare with Table 6 as reference values, not guaranteed targets.

## Validate the SEN notebook

1. Open `notebook/train-sen.ipynb`; choose T4x2 and `MODE="smoke"`, `BATCH_SIZE=64`, `GPU_IDS=[0,1]`, `SEED=42`. Confirm the session reports both devices. The smoke batch itself is too small to demonstrate full-batch memory use.
2. Set `MODE="preflight"` and run one full global batch through forward/backward/update. Verify the preflight records observed 32/32 device shards, logits are `[64,283]`, BatchNorm is absent, loss/gradients are finite, and peak memory is logged separately for each GPU.
3. Confirm audit counts for train and holdout against attached data. The currently audited snapshot expects 4,970 usable SEN train rows and 448 holdout rows after filtering; treat these as checks to recompute, not values to force. Holdout writers must have at least one usable train image.
4. After preflight passes, set `MODE="train"`, `TARGET_EPOCHS=400`, `LEARNING_RATE=5e-4`, `BATCH_SIZE=64`; train and resume with the same contract. Select best checkpoint by holdout top-1 writer accuracy. Do not use validation1/test to select SEN.

## Saving and reporting

- Keep `best.pt`, `last.pt`, run manifest and history in Kaggle working output. Before a Kaggle session ends, save/download the output or attach the prior notebook output as Input for resume.
- Record actual runtime, data counts, augmentation settings, batch/GPU topology, epoch, selected metric and checkpoint path in the experiment record.
- Keep OCR and SEN outputs separate. This feature stops before loading SEN into M3 or running M4/joint adaptation.

## Expected outcome

After the Kaggle smoke and preflight gates pass, both notebooks can resume toward 400 epochs without changing the locked configuration. The intended outputs are one selected OCR checkpoint and final CER/WER per variant, plus one independent SEN writer checkpoint and holdout accuracy. Those training outputs are not available until Kaggle runs are performed.
