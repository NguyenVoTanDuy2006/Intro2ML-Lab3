# Validation: Handwriting Collection Benchmark

**Date:** 2026-12-03  
**Artifact:** `notebook/benchmark-handwriting-collection.ipynb`

## Local checks passed

- `nbformat` validation and Python AST parsing passed for all six code cells. The 13-cell notebook has stable cell IDs, no saved outputs and no execution counts.
- The architecture cell exactly matches cell 3 of `notebook/benchmark-iam-ocr.ipynb` (SHA-256 `ab8cf4f9e6d40197a4d4c8f59470d84a898d85493e442948783fd983effa57ef`). Static comparison confirmed the checkpoint dataset/version, five checkpoint paths, selected epochs, checkpoint hashes, M1 completion hash, model variants and model order match the source IAM benchmark configuration.
- `.venv/bin/python tmp/jupyter-notebook/verify_collection_definitions.py` passed the local manifest/schema/fold checks, language decisions, token conversion, metrics, directory/ZIP reader parity and unsafe/duplicate-path cases. It confirmed 122,135 rows: 18,476 German exclusions, 2,615 unscorable rows and 101,044 eligible samples. Eligible groups: CVL line 10,980; CVL word 84,514; WashingtonDB line 656; WashingtonDB word 4,894. It also verified German text-code-6 words without umlauts are excluded and accented English text remains eligible.
- `.venv/bin/python tmp/jupyter-notebook/full_local_audit.py` passed the manifest and metadata locks, all 123,741 referenced-file content hashes, source/fold provenance hashes and decoding of all 101,044 eligible images. Snapshot hashes matched `contracts/collection-input.md`.
- `.venv/bin/python tmp/jupyter-notebook/verify_modes_artifacts.py` passed controlled mode-gate checks: invalid mode fails before runtime/model/data work; preflight writes readiness without collection discovery or accuracy files; checkpoint failure cannot publish readiness; benchmark invokes checkpoint validation and synthetic preflight before collection discovery. A CPU evaluator fixture covered all four source/type groups and a one-sample tail batch. Streaming reconciliation fixtures covered Unicode/quoted text, five model rows plus twenty group rows, CER above 100%, 1e-10 percentage-point agreement and rejection of missing, duplicate, reordered or altered references/metadata.
- `.venv/bin/python tmp/jupyter-notebook/verify_failure_lifecycle.py` confirmed occupied run IDs are rejected, model-forward exceptions propagate with evaluator state cleared, and changing one referenced image's bytes fails the locked content-inventory audit.
- `.venv/bin/python tmp/jupyter-notebook/verify_interrupted_publication.py` injected a failure at prediction reconciliation after all five fixture passes. The run retained `predictions.csv.partial`, wrote `failure_report.json`, removed/withheld final summaries and left the manifest `incomplete`.

The local environment lacks `scikit-image` and CUDA. CPU definition fixtures stubbed only the resize import; tested fixture images did not require resizing. The full local image audit decodes images with Pillow but does not run model inference. No real checkpoint bundle was loaded locally.

## Kaggle acceptance remains pending

- **T029:** Not run. There is no live two-T4 Kaggle session in this workspace, and the notebook has not been published or executed on Kaggle. Local stubs do not establish checkpoint-load, style-shape or 8/8 DataParallel behavior on T4.
- **T030:** Not run. The Kaggle collection upload version is still unconfirmed (`COLLECTION_DECLARED_VERSION = None`); no full five-model accuracy result or Kaggle output is claimed.

Do not report fixture scores as experimental accuracy. Run T029 with only checkpoint dataset v13 attached, then confirm the collection version and run T030 before treating results as a benchmark.
