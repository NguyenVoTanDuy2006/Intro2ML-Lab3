# Notebook Run Configuration Contract

Notebook: `notebook/benchmark-handwriting-collection.ipynb` (planned).

| Field | Default / contract |
| --- | --- |
| MODE | `preflight`; exactly `preflight` or `benchmark` |
| COLLECTION_DATASET | `nvtd1796/lab3-handwriting-recognition-collection` |
| COLLECTION_ROOT | empty for unambiguous discovery; explicit root must contain manifest/metadata |
| COLLECTION_STORAGE | `auto`; allowed auto/directory/zip; auto rejects conflicting representations |
| COLLECTION_LOCK | pinned byte hashes, counts and referenced-content digest in collection-input contract |
| CHECKPOINT_DATASET / VERSION | `nvtd1796/iam-fast-fwa-checkpoints` / 13 |
| CHECKPOINT_ROOT | optional explicit override; reject multiple valid auto-discovery candidates |
| MODEL_INPUTS | Copy exact five path/epoch/hash entries and M1 last hash from IAM benchmark |
| TRAINING_IAM_FINGERPRINT | `9468ac21e717d4d3e8252bbb952c8d49afcfb98fcd46215ff3e5a9b89106613e` |
| IMAGE_SIZE / GPU_IDS / BATCH_SIZE | `(124,1751)` / `[0,1]` / 16 |
| SEED | 42; seed CPU/NumPy/CUDA before execution |
| NUM_WORKERS | 0; serial bounded image loading for either representation |
| REFERENCE_POLICY | `washington-readable-v1`; full immutable table in reference-conversion contract |
| GERMAN_TEXT_CODES | CVL text code 6; fixed source-based filtering |
| OUTPUT_ROOT | `/kaggle/working/benchmark-collection` |
| BENCHMARK_ID | empty generates collection-mode timestamp/UUID; existing nonempty folder rejected |

Fixed protocol: five model order M1/M2/M3/M4-global/M4-local; DataParallel batch-first gather; float32, eval/no-grad; synthetic 8/8 preflight; one accuracy pass per model; no sampling, train mode, adaptation, timing loops or auto batch reduction. Tail batch is evaluated in full even if fewer devices receive samples.

Preflight must not open manifest, metadata, archive or discover collection roots. Benchmark repeats all five checks first. Configuration/manifest must distinguish immutable checkpoint training identity from evaluation collection identity. Record resolved paths, all policy values and runtime versions in each run.
