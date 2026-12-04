# FAST English IAM notebooks

These notebooks are standalone Kaggle workflows for the English IAM part of FAST. `train-ocr.ipynb` runs one OCR variant per run (`M1`, `M2`, or `M3`); `train-sen.ipynb` trains the independent writer classifier; `train-fwa.ipynb` jointly fine-tunes M3 with the SEN encoder and style bridge.

## Source and adaptations

The reference checkout is `external/Fast-Writer-Adaptation/`, audited at commit `5e868b55eafb7acdfef915b995ffb827fc5b03bd`. The author files used as references are:

- `model/model.py`: OCR HETR topology, HAM placement and SEN/WID feature layout. The IAM alphabet/order is taken from the author dataset loader.
- `configure/IAM_dataset.py`: IAM split and writer metadata.
- `configure/Preprocessing.py`: grayscale normalization, aspect-ratio resize/padding, and rotation/shear transform behavior.
- `train_CTC_HAM_Vis_Contex.py` and `train_WID.py`: published IAM run settings and loss behavior.
- `train_FWA.py`: IAM joint training, checkpoint input, optimizer and the code's global-style-only Bridge. The standalone FWA notebook adds the paper's local-style connection (Section 3, Fig. 5, Eqs. 14–20), because the IAM source code omits that paper component.
- `notebook/HETR/sample-notebook.ipynb` (removed; available in Git history at commit `5cdb55c`): Kaggle path discovery, strict IAM audit, atomic checkpoints, resumable batch sampler, history logging and session budget handling.

That sample notebook is referenced only for notebook organization and Kaggle workflow patterns. FWA architecture and training settings come from the FAST paper where specified, then the author's `train_FWA.py` when the paper leaves a value open.

The legacy author train scripts are not imported because the local audit found data-collation, output-directory and adaptation-validation issues. The notebooks adapt the reference while leaving the checkout unchanged. Project choices include OCR ablation switches, the SEN four-convolution topology without BatchNorm, seed 42, checkpoint metric tie-breaks, and the SEN holdout writer filter. The no-BatchNorm choice differs from current upstream WIDNN calls, which pass `batch_norm=True` to ConvBlock; the notebook documents this as an explicit adaptation, not as upstream behavior.

## Kaggle workflow

1. Attach an extracted IAM input with `lines/`, `lines.txt`, `forms.txt`, and the repository split lists. Set `IAM_ROOT` explicitly if automatic discovery finds zero or multiple valid roots.
2. Run OCR with GPU enabled. OCR defaults to GPU 0 with global batch 20. SEN expects two visible T4 devices and global batch 64, split 32 per GPU.
3. Keep `MODE="smoke"` for a tiny pipeline check, then use `MODE="preflight"` for one full paper-sized batch. Change to `MODE="train"` only after the model/data/checkpoint checks pass.
4. Training checkpoints go under `/kaggle/working/weights/<RUN_NAME>/train/<TASK>/<VARIANT>/` (`SEN` is the SEN variant). Smoke and preflight outputs use their own mode directories. `last.pt` is written after each completed epoch; the loop stops between epochs when the session time budget is reached. OCR also stops after 60 consecutive epochs without a lower validation CER; the counter is saved and restored on resume. The 400-epoch target remains the maximum, and `best.pt` tracks the selected validation checkpoint. For a new Kaggle session, attach the prior Kaggle output as an Input, then set `RESUME="auto"` or give its compatible `last.pt` path.
5. `history.json` stores per-epoch training and validation loss, OCR validation CER/WER or SEN holdout top-1 accuracy, elapsed time and peak GPU memory by device. The OCR CTC objective used for each optimizer update is the batch sum; the logged epoch loss is normalized by the number of samples. Use the stored numbers to draw plots later; the notebooks do not save plot images.

## Joint FWA run

1. Complete OCR M3 and independent SEN training first. Attach both selected `best.pt` files as Kaggle Inputs. M1 and M2 checkpoints are comparison baselines and are not inputs to FWA.
2. Attach the private Kaggle dataset `nvtd1796/iam-fast-english-checkpoints` to `train-fwa.ipynb`. It contains M1/M2/M3/SEN selected checkpoints and metadata. The notebook defaults `M3_CHECKPOINT` and `SEN_CHECKPOINT` to the packaged M3/SEN paths; set `IAM_ROOT` only if automatic discovery finds zero or multiple IAM roots. Run separately with `STYLE_VARIANT="global"` and `STYLE_VARIANT="connection2_tau3"`.
3. Leave `MODE="preflight"` for each variant first. FWA requires both Kaggle GPUs `[0,1]` and uses `DistributedDataParallel` (torchrun); global train batch 16 is split 8/8 and validation batch 4 is split 2/2. Preflight checks both observed shards, strict checkpoint loading, logits, the selected branch's adapter shapes, finite gradients, and memory on both GPUs. After reviewing both outputs, set `MODE="train"`; each Kaggle session runs whole epochs within the time budget and resumes only with the matching run contract and M3/SEN hashes.
4. Both variants use RMSProp `0.0005`, CTC sum reduction, train batch 16, validation batch 4, and up to 400 epochs. The author IAM Bridge is global-only; `connection2_tau3` adds the paper's Connection 2 local path. τ=3 is reported in the paper's CASIA Table 5, not as an IAM-specific setting. The notebook uses four DataLoader workers from the FWA script.
   Each rank's local BatchNorm batch is 8; this can change BatchNorm statistics compared with the author's single-GPU batch-16 implementation. The notebook records this topology and per-GPU peak memory in its run artifacts.
5. FWA selects by validation1 CER, then WER, locks the selected checkpoint after 400 epochs, and keeps final test evaluation disabled by default. Set `RUN_FINAL_TEST=True` only after the matching variant's lock exists. Compare with the `+HAM +Vis +SEN` row in Table 6 as a reference, not a guaranteed result.

The notebooks do not install or replace Kaggle's CUDA-enabled PyTorch. They print and record Python, PyTorch, CUDA, NumPy, Pillow, scikit-image and GPU versions for each run. `last.pt` stores model, optimizer, epoch, history, RNG states and the immutable run contract; resume rejects a mismatch in the contract. Do not commit IAM images, weights, or Kaggle output artifacts.

## Known reproducibility gap

The locked M4 checkpoints come from runs `iam_fwa_m3_sen_ddp2_global_best119_bncal` and `iam_fwa_m3_sen_ddp2_connection2_tau3_best19_bncal`. Both initialize from an earlier run (epoch 119 and 19) and recalibrate adapter BatchNorm before validation. `train-fwa.ipynb` does not contain that recalibration step, and the fine-tune notebooks that produced these two runs are not in this repository. Until they are added, the settings are recorded only in each run's `run_manifest.json`.

## Archived notebooks

`archive/debug-fwa-memory.ipynb` holds the FWA memory, quality and BatchNorm diagnostics. It is not part of the reproduction path.

## CVL + WashingtonDB collection benchmark

`benchmark-handwriting-collection.ipynb` evaluates five locked IAM checkpoints on the separate collection `nvtd1796/lab3-handwriting-recognition-collection`: M1, M2, M3, M4-global and M4-local. Attach that dataset and `nvtd1796/iam-fast-fwa-checkpoints` version 13 before a Kaggle run. The dataset upload/version must be confirmed in Kaggle; the notebook does not upload or publish data.

The notebook has exactly two modes. `MODE="preflight"` is the default and checks the five checkpoint bundles plus synthetic batch-16 DataParallel forwards on GPUs 0 and 1; expected shards are 8/8. It stops without discovering or reading the collection. Set `MODE="benchmark"` to repeat preflight and then audit/evaluate. There is no training, smoke mode, speed timing, BatchNorm recalibration or checkpoint selection on this collection.

Set `COLLECTION_ROOT` only when root discovery is ambiguous or the dataset is mounted elsewhere. Set `COLLECTION_STORAGE` to `"zip"` for `sources.zip`, `"directory"` for extracted `sources/`, or leave `"auto"` to require exactly one representation. The pinned manifest, metadata, source and file-content hashes reject changed snapshots. `COLLECTION_DECLARED_VERSION` remains `None` until the actual Kaggle version is confirmed.

The benchmark evaluates every labeled English line and word from all original splits. It excludes CVL text code 6 (the German *Faust* passage) by source identity, so German words without umlauts are still excluded and accented names in English text remain. Page/cropped-page images and unresolved line transcripts appear in `coverage.csv` but are not scored. WashingtonDB references use the disclosed, hashed `washington-readable-v1` token table; consult each run's `reference_policy.json` before interpreting those CER/WER values.

Images are decoded and preprocessed one batch at a time, with `NUM_WORKERS=0`; only one model is on GPU at a time. The run writes `predictions.csv.partial` during scoring, then checks exact ordered coverage and recomputes every score before publishing `predictions.csv`, five overall rows and twenty source/type rows. A complete `run_manifest.json` is the publication marker. Overall metrics combine line and word images with overlapping content and are not an independent-image test set or a direct reproduction of FAST paper results.

## Scope and reporting

M1/M2/M3 report validation1 and final test CER/WER after checkpoint selection. Final OCR test evaluation may follow either 400 epochs or an early stop, and remains opt-in. SEN selects on the filtered holdout carved from IAM train; IAM validation1/test are not writer-ID selection sets. FWA runs global-only and Connection 2 from the same M3/SEN sources in separate directories, then reports each locked test result for comparison with the final Table 6 row. None of the paper's metrics are guaranteed to match exactly.
