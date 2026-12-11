# Collection Input Contract

Dataset ref: `nvtd1796/lab3-handwriting-recognition-collection` (availability/version must be confirmed before execution). Collection id: `lab3-new-dataset-original`; row dataset_label: `tập gốc`.

## Root and logical paths

Collection root contains `manifest.csv` and `metadata.json`, plus either extracted `sources/` or `sources.zip`. ZIP entries in the prepared upload start with `sources/`; join manifest paths directly to the archive member names, without prepending a second sources folder. Nested Kaggle extraction wrappers are supported by discovering manifest/metadata roots and mapping exactly one directory/archive to the same logical source paths. Never guess between conflicting representations; explicit COLLECTION_ROOT/STORAGE must select an unambiguous logical payload.

Candidate discovery checks the two known Kaggle mount forms `/kaggle/input/lab3-handwriting-recognition-collection` and `/kaggle/input/datasets/nvtd1796/lab3-handwriting-recognition-collection`, with bounded search below the selected mount for wrappers. Do not crawl unrelated inputs or discover collection during preflight mode.

Direct reads and ZIP reads expose the same `CollectionStore` operations: exists, read_bytes, open_image and inventory. Reject absolute/traversal paths, symlinks escaping the root, duplicate ZIP member names and image keys. Close image/member handles promptly. No extraction is required. If a malformed/unsupported layout is found, report expected layout and observed candidates.

## Snapshot locks

| Component | SHA-256 / count |
| --- | --- |
| manifest.csv bytes | `8ab39051e02e5078e199ea91f5a56ba52b15e6c6c65591faa1b82727cdfcce93` |
| metadata.json bytes | `615c0867e0d9850ee9dbbb5e656cf311139482bd1be498e60409d1e7bd0f2d65` |
| referenced file content inventory | `21652d5127490c9ac27014ecb0be300531cc09097fe797a56bdc480f6fe0b59d` |
| unique referenced image/annotation files | 123,741 |
| images | 122,135 |
| image bytes (diagnostic only) | 6,651,627,884 |

Inventory definition: take unique nonempty image_path and annotation_path from every manifest row, sort lexicographically, and hash UTF-8 records `path + NUL + decimal byte size + NUL + lowercase SHA256(file bytes) + LF`. The resulting digest pins actual referenced data, not only filenames/sizes. Compute against logical bytes in either representation before inference. Pin readmes and split files below separately. Archive SHA may be recorded as transport provenance but is not the canonical content identity.

Known metadata omissions (local raw archives excluded from Kaggle transport) do not require opening raw archive paths during audit. Metadata archive entries describe provenance, not required runtime payload.

## Manifest and audit

Use UTF-8-sig CSV decoding, declared source schema and exact known sources/types. Image identity is source_id plus image_path; annotation ID alone is not unique. Decode fold_splits as a map with exactly cv1–cv4 for Washington line/word; preserve memberships and do not materialize four copies. Source paths in annotations must exist even for unscored page rows.

Decision precedence: exclude German source text 6 first; then classify page/cropped_page as unscorable; then known missing/ambiguous labels; otherwise require labeled nonempty line/word and a valid conversion. Unexpected label_status/format/source/text code is an error. Decode and validate each eligible image before inference, discard pixels after audit, and decode again by batch for each model. No tolerance-based skip on decode errors.

Expected categories: 18,476 German; 2,588 other unscorable page/cropped; 27 other missing-label lines; 101,044 eligible. Expected groups: CVL line 10,980; CVL word 84,514; Washington line 656; Washington word 4,894. Eligible list is deterministic manifest order. References/denominators/OOV inventory and ordered eligible-list digest are frozen before first model prediction.

A changed snapshot must fail; accepting it requires an intentional new lock/profile with recomputed content hashes and evidence, never a permissive ignore-hash switch.

## Source evidence hashes

```json
{
  "sources/cvl/readme.txt": "b97388230a7f63fc4a46cead28e45f28ef0a642a01a57c265bb386c1c5128592",
  "sources/washingtondb/README.txt": "53863be55740c037c99677b9726db140a51f54bd183b528b97a7165328b67b58",
  "sources/washingtondb/sets/cv1/train.txt": "a64380d35128497a93882900214d86a8fd0d85bbf3f87c3d580463d5dd608898",
  "sources/washingtondb/sets/cv1/valid.txt": "7fd44e2bbefdecdb8e142b96efe36e29fe98ae38111db97e07a0ef20ce9f5e27",
  "sources/washingtondb/sets/cv1/test.txt": "722a929559b78670558652d64cfc96c0cac24fde782b6c0364181b6a33e33922",
  "sources/washingtondb/sets/cv2/train.txt": "3c98f2b0e54f8528fcf5e2550de5fc7f5711780b12f6207f97aa93cf887fb4f9",
  "sources/washingtondb/sets/cv2/valid.txt": "722a929559b78670558652d64cfc96c0cac24fde782b6c0364181b6a33e33922",
  "sources/washingtondb/sets/cv2/test.txt": "2898148519391f45749f957d5183266d1a2c4c40e0ba206b6431c2bf85c9f7a0",
  "sources/washingtondb/sets/cv3/train.txt": "199255b726c1c2b5e435f0586b85fcacfee0fe961817aedb181c2e094eeb447b",
  "sources/washingtondb/sets/cv3/valid.txt": "2898148519391f45749f957d5183266d1a2c4c40e0ba206b6431c2bf85c9f7a0",
  "sources/washingtondb/sets/cv3/test.txt": "43cd3d2cdef7fbea4b2bc253422660781cdefd3c128716056177813570f468f5",
  "sources/washingtondb/sets/cv4/train.txt": "7b9902b36c6b5991d584adc47ce7cf8ff33155e8911baba931bcc24eb39b6ec0",
  "sources/washingtondb/sets/cv4/valid.txt": "43cd3d2cdef7fbea4b2bc253422660781cdefd3c128716056177813570f468f5",
  "sources/washingtondb/sets/cv4/test.txt": "7fd44e2bbefdecdb8e142b96efe36e29fe98ae38111db97e07a0ef20ce9f5e27"
}
```
