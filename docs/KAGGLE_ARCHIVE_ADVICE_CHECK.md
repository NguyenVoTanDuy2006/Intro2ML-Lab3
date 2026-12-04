# Kaggle archive advice: verification

**Checked:** 2026-12-05
**Scope:** Kaggle Dataset upload and Notebook use, with the Lab 3 CVL-only package as a concrete example.

## Findings

The quoted advice is partly right, but its statement that users must extract the archive again in every Kaggle session does not describe the normal Kaggle Dataset workflow. Kaggle's current documentation says uploaded ZIP/7z archives are unpacked on Kaggle's side, with their directory structure preserved, so their contents can be accessed from a Notebook without a manual `unzip` step. Kaggle also recommends archives for a dataset made of many small files. ([Kaggle Datasets documentation](https://www.kaggle.com/docs/datasets))

Manual extraction is repeated when a notebook extracts an archive into temporary/session storage. Kaggle documents that scratch space outside `/kaggle/working` is not saved beyond the current session; `Save & Run All` also runs in a clean session. A manually extracted copy can be saved as Notebook output (up to 20 GB) and attached to another Notebook, but that is a separate step. It is not necessary when using Kaggle's unpacked Dataset input. ([Kaggle Notebooks documentation](https://www.kaggle.com/docs/notebooks))

Kaggle documents **4 CPU cores** for CPU notebooks and for its listed GPU notebook configurations. The same page says CPU platforms can vary. Thus “four cores” is verified; “the CPU is slow” is workload-dependent and cannot be concluded from core count alone. Archive extraction time also depends on compression ratio, storage throughput, and file count. ([Kaggle Notebooks documentation](https://www.kaggle.com/docs/notebooks))

Batching extraction and processing is a reasonable producer/consumer strategy if an application-level archive really must be processed during the notebook run. Python can expose a ZIP member as a file-like stream and schedule work in threads or processes; `zlib` releases the GIL during its work. This establishes that streaming and concurrency are available, not that a particular OCR pipeline will get faster. Kaggle has already uncompressed an archive uploaded as a Dataset, so that archive may not be present in the Notebook input to stream. Benchmark any runtime pipeline on the actual workload; decompression and preprocessing can compete for the same four cores. ([Python `zipfile`](https://docs.python.org/3.12/library/zipfile.html), [`concurrent.futures`](https://docs.python.org/3.12/library/concurrent.futures.html), [Python Library FAQ](https://docs.python.org/3.12/faq/library.html))

Archive ingestion can reveal structural issues such as invalid member paths or a corrupt archive, but it does not prove that annotations, labels, or image contents are semantically correct. Kaggle's 50-file limit is explicitly for top-level files. Uploading an archive can avoid submitting a flat directory with thousands of top-level items, and Kaggle recommends archives for many small files. However, Kaggle unpacks uploaded archives while processing a Dataset, so this does not promise fewer files or less small-file I/O in Notebook inputs. The 200 GB Dataset limit applies after unpacking. ([Kaggle Datasets documentation](https://www.kaggle.com/docs/datasets))

## Check against the Lab 3 CVL package

The prepared CVL-only upload is `data/newDataset/cvl-kaggle-upload/`:

- `sources.zip`: **118,190 files**, **5,444,169,254 bytes** on disk, expanding to **6,714,258,705 bytes**.
- `manifest.csv`: **116,585 rows** — 114,981 CVL 1.1 samples and 1,604 CVL cropped-page samples.
- ZIP members preserve the `sources/cvl/` and `sources/cvl_cropped/` trees. Validation found no apostrophes in member filenames, no WashingtonDB entries, and matching CRC/file sizes versus the corresponding entries in the sanitized combined package.
- The earlier Kaggle rejection explicitly named apostrophes in paths inside `sources.zip`. That was a filename validation problem, not evidence that ZIP packaging itself failed. The CVL-only package now replaces apostrophes in image paths while preserving image bytes, `sample_id`, and transcription labels.

Under Kaggle's documented Dataset workflow, attach the CVL Dataset as a Notebook input and read the expanded tree under `/kaggle/input/<dataset-slug>/sources/...`. Do not unzip `sources.zip` in every run unless Kaggle's resulting layout for this specific upload differs from the documented behavior. If a Notebook does receive a ZIP that it must unpack, extracting it into scratch will be repeated in clean sessions; saving that extracted copy as Notebook output is an alternative, subject to the documented output limit. Batch streaming may help when random-access storage is not needed, but benchmark it.

## Decision

| Claim | Assessment |
|---|---|
| Archive many small files before Kaggle upload | Supported by Kaggle's recommendation. It helps upload layout/top-level file handling, but Kaggle unpacks it afterward. |
| Manually unzip in the Notebook | Normally unnecessary for Kaggle Dataset ZIP uploads; Kaggle says it unpacks uploaded archives server-side. |
| Repeat extraction in every new session | True only for manual extraction into ephemeral runtime storage, not the normal mounted Dataset workflow. |
| Kaggle Notebook has four CPUs | Verified by current Notebook docs; this is four CPU cores, with platforms varying. |
| Kaggle CPU is always too slow | Not established; benchmark the concrete extraction/preprocessing workload. |
| Extract in batches while processing | Reasonable optimization if manual runtime extraction is required; benefit is workload-dependent. |
| Archive processing catches all data-format problems | Overstated; it can reveal archive/path issues, not semantic label or image-quality errors. |

## Sources

1. Kaggle, [Getting Started on Kaggle: Datasets](https://www.kaggle.com/docs/datasets) — archives, server-side unpacking, top-level file limit, Dataset size limit.
2. Kaggle, [Getting Started on Kaggle: Notebooks](https://www.kaggle.com/docs/notebooks) — Notebook CPU specifications, session resources, clean `Save & Run All` sessions, and temporary scratch-space behavior.
3. Python 3.12, [`zipfile`](https://docs.python.org/3.12/library/zipfile.html), [`concurrent.futures`](https://docs.python.org/3.12/library/concurrent.futures.html), and [Library and Extension FAQ](https://docs.python.org/3.12/faq/library.html) — file-like streaming, asynchronous tasks, and `zlib` releasing the GIL.
4. Repository evidence: `data/newDataset/cvl-kaggle-upload/manifest.csv`, `sources.zip`, and the previous Kaggle error listing forbidden apostrophes inside `sources.zip`.
