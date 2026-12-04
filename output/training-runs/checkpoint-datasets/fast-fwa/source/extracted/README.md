# IAM English FAST Checkpoints

Private checkpoint bundle for the Kaggle IAM FWA workflow. It contains the validation-selected `best.pt` files for OCR baselines M1/M2, the M3 FWA recognizer, and the independent SEN model. The IAM image dataset is not included.

## Kaggle input paths

- FWA recognizer: `/kaggle/input/iam-fast-english-checkpoints/M3_best.pt`
- FWA style extractor: `/kaggle/input/iam-fast-english-checkpoints/SEN_best.pt`
- OCR baselines: `/kaggle/input/iam-fast-english-checkpoints/M1_best.pt` and `M2_best.pt`

The FWA notebook's M3 and SEN checkpoint settings can use these paths. The notebook still requires the IAM dataset as a separate Kaggle input.

## Contents and validation

| Model | Best epoch | Selection set | CER | WER / top-1 |
|---|---:|---|---:|---:|
| M1 | 192 | validation1 (747 lines) | 5.4515% | 20.2885% |
| M2 | 153 | validation1 (747 lines) | 4.7203% | 18.1790% |
| M3 | 222 | validation1 (747 lines) | 4.6044% | 17.6361% |
| SEN | 338 | IAM train holdout (448 usable lines) | — | top-1 76.34% |

All four checkpoints passed `torch.load(..., weights_only=True)`, strict model `load_state_dict`, and a single-image forward-shape check. The OCR checkpoints share the same IAM fingerprint, image size, and alphabet; M3 enables HAM and visual/context fusion. SEN has 283 writer classes and the same IAM fingerprint.

`*_metadata.json` records each checkpoint contract, SHA-256, validation result, and source path. Original run manifests and histories are included where they exist. M1 did not have a separate `run_manifest.json` or `history.json`; its contract, selected epoch, and validation metrics are present in its checkpoint bundle.

Only selected `best.pt` files are included. `last.pt` resumable optimizer states are omitted because this bundle is for FWA initialization and model comparison, not continuing OCR/SEN training.

Licensing/provenance: model artifacts were trained from the FAST implementation and IAM data. This private bundle does not contain IAM source images; follow the terms of the source code and IAM dataset.
