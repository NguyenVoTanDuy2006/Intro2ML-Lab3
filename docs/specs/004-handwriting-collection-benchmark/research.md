# Research: Collection Benchmark

**Date**: 2026-12-03. Evidence inspected: existing IAM benchmark, source manifest/metadata/build_manifest.py and bundled CVL/Washington readmes. Two read-only research agents investigated collection I/O and Washington token conversion.

## 1. Reuse and training provenance

**Decision**: Preserve five architectures, checkpoint v13 selected epochs/hashes, strict contract validation, preflight and batch-first DataParallel wrapper from `notebook/benchmark-iam-ocr.ipynb`. Rename the IAM fingerprint constant to clarify that it describes training data; add separate collection locks.

**Rationale**: A new evaluation dataset must not invalidate the correct IAM training contract or change the checkpoint being compared. The existing wrapper returns `[B,T,C]` before DataParallel gather.

**Alternatives considered**: Replacing training fingerprint with collection fingerprint breaks checkpoint compatibility. Training/fine-tuning and a common guessed architecture violate the spec.

## 2. Dataset identity and language

**Decision**: Use the manifest's image path as the unique row identity with source_id; preserve its row order. German-first exclusion uses CVL page text code `6`, propagated from page to line/word/cropped page. Keep the other codes 1,2,3,4,7,8 as English. This code mapping is derived from the actual labeled pages, not the ordinal position in CVL readme's prose list.

**Rationale**: Local examples include English code 3 “Mailüfterl is an Austrian nickname…” and German code 6 “Werd ich zum Augenblicke sagen”. Umlaut detection misclassifies both German sentences without diacritics and English names with them. The CVL readme identifies the seven source passages, including Goethe's Faust.

**Alternatives considered**: Language model inference per word, stripping accents, or dropping every OOV sample is neither reliable nor the requested source-based exclusion.

**Measured coverage**: 122,135 total; 18,476 German (310 page, 310 cropped page, 2,466 line, 15,390 word). Remaining unscorable: 2,588 page/cropped and 27 missing-label lines. Eligible: CVL line 10,980; CVL word 84,514; Washington line 656; Washington word 4,894. The single multiple-region line is German and counted only under German exclusion.

## 3. Washington reference conversion

**Decision**: Adopt versioned `washington-readable-v1` in [reference-conversion.md](contracts/reference-conversion.md). Enumerate all 33 observed special tokens and reject unknown tokens. Keep original labels and rendered references. Retain long s as `ſ`, render historical ampersand as `&`, and render the signature token as `G.W.` by an explicit editorial convention. This is a project readable-transcription policy; no official exhaustive Unicode mapping was found.

**Rationale/evidence**: The bundled readme defines hyphen-separated characters, pipe-separated words, period/comma and historical long s/ordinals. The [official Washington database page](https://fki.tic.heia-fr.ch/databases/washington-database) confirms source and scope. The [Flor/Sarah research converter](https://github.com/arthurflor23/handwritten-text-recognition/blob/master/sarah/data/source/washington.py) supplies corroborating mappings for punctuation, parentheses and initials. Local word images were inspected for `s_sq`, `s_qo`, `s_qt`, `s_et`, `s_bl`, `s_br`, `s_lb`, `s_sl`, `s_GW`. Relevant IDs and decisions are listed in the contract. This visual interpretation is distinguished from documented source definitions.

**Alternatives considered**: Copying the external converter wholesale would remove converted hyphens, collapse long s to s, and map `s_et` to v; those are unsuitable silent normalizations. Scoring raw strings such as `s_pt` measures encoding artifacts. Guessing unknown tokens or excluding affected samples fails coverage. A fully diplomatic glyph transcription is a different protocol, so renderings must be disclosed in results.

## 4. Input and memory

**Decision**: Support direct sources and direct reads from `sources.zip` via one logical store. Default serial loading (`num_workers=0`), one preprocessed batch, no eager tensor cache, one GPU model at a time, score counters and streamed CSVs.

**Rationale**: Eager float32 inputs for 101,044 samples require approximately 81.73 GiB; batch 16 inputs require 13.25 MiB before model/loader overhead. Existing IAM `make_test_batches` and predictions lists must be replaced. Keeping original preprocessing avoids changing the experiment.

**Alternatives considered**: Full extraction adds working-disk pressure and nesting hazards; keeping every batch in RAM/VRAM exceeds practical limits; sharing ZIP handles with multiple workers risks handle ownership bugs. ZIP/direct parity must be verified at logical paths.

## 5. Fingerprints and artifact integrity

**Decision**: Pin manifest and metadata byte hashes, counts and a canonical referenced-file content digest. Hash sorted unique image/annotation paths using UTF-8 records `path + NUL + decimal_size + NUL + content_sha256 + LF`. Include source readmes and Washington split lists via separate provenance hashes. A compressed archive hash may also be recorded but is not the logical dataset identity.

**Rationale**: Counts and path/size hashes do not detect content replacement. Archive bytes can change when identical content is repacked; individual content digest works for ZIP and extracted access.

**Measured locks**: manifest `8ab39051e02e5078e199ea91f5a56ba52b15e6c6c65591faa1b82727cdfcce93`; metadata `615c0867e0d9850ee9dbbb5e656cf311139482bd1be498e60409d1e7bd0f2d65`. Referenced-content lock: `21652d5127490c9ac27014ecb0be300531cc09097fe797a56bdc480f6fe0b59d` across 123,741 unique referenced files. Full algorithm and source evidence hashes are recorded in the collection-input contract.

**Alternatives considered**: One number called dataset fingerprint for both training and evaluation obscures provenance. Auto-accepting a changed manifest or archive violates snapshot pinning.

**Decision**: Write staged predictions incrementally, verify count/order and recompute aggregate metrics before publishing final names; write `complete` manifest last. Retain incomplete predictions under `.partial` with failure details.

**Rationale**: Five models ×101,044 rows need not live in Python lists. Filesystem rename cannot atomically publish multiple artifacts, so manifest completion is the authoritative commit marker.
