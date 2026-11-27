"""Tests for deterministic Chinese corpus metadata and split contracts."""

from __future__ import annotations

import struct
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from lab3.chinese.data.manifest import (
    Sample,
    build_vocabulary,
    create_stage_manifests,
    derive_sen_writer_map,
    inventory_source_archives,
    iter_dataset_samples,
    manifest_fingerprint,
)
from fixtures import dgrl_page, gnt_record


def _samples() -> list[Sample]:
    values: list[Sample] = []
    for writer in range(10):
        canonical = f"HWDB2.0:{writer:03d}"
        for line in range(3):
            values.append(Sample(
                sample_id=f"line-{writer}-{line}", source_dataset="HWDB2.0",
                source_partition="train", member_path=f"{writer:03d}-P16.dgrl",
                record_offset=None, line_index=line, data_level="line",
                transcription="你好", raw_tags=("c4e3", "bac3"), writer_id=f"{writer:03d}",
                canonical_writer_id=canonical, sen_writer_id=None, width=80, height=24,
            ))
        values.append(Sample(
            sample_id=f"char-{writer}", source_dataset="HWDB1.0",
            source_partition="train", member_path=f"{writer:03d}-f.gnt",
            record_offset=0, line_index=None, data_level="character",
            transcription="你", raw_tags=("c4e3",), writer_id=f"{writer:03d}",
            canonical_writer_id=canonical, sen_writer_id=None, width=12, height=16,
        ))
    return values


class ManifestTests(unittest.TestCase):
    def test_vocabulary_is_sorted_deduplicated_and_maps_text_to_ids(self) -> None:
        vocabulary = build_vocabulary(["你", "好", "你"])
        self.assertEqual(vocabulary.classes, ("你", "好"))
        self.assertEqual(vocabulary.class_to_id, {"你": 0, "好": 1})

    def test_sen_writer_ids_separate_character_and_line_domains(self) -> None:
        mapping = derive_sen_writer_map(_samples())
        self.assertEqual(mapping["HWDB2.0:000|character"], 0)
        self.assertEqual(mapping["HWDB2.0:000|line"], 1)
        self.assertEqual(len(set(mapping.values())), 20)

    def test_pilot_ocr_split_is_writer_disjoint_and_sen_split_retains_classes(self) -> None:
        bundle = create_stage_manifests(_samples(), mode="pilot", seed=42, ocr_dev_fraction=0.2, sen_dev_fraction=0.25)
        manifests = {manifest.stage: manifest for manifest in bundle.stage_manifests}
        train_ids = set(manifests["m0_train"].sample_ids)
        dev_ids = set(manifests["ocr_dev"].sample_ids)
        by_id = {sample.sample_id: sample for sample in bundle.samples}
        train_writers = {by_id[sample_id].canonical_writer_id for sample_id in train_ids}
        dev_writers = {by_id[sample_id].canonical_writer_id for sample_id in dev_ids}
        self.assertFalse(train_writers & dev_writers)
        sen_train = {by_id[sample_id].sen_writer_id for sample_id in manifests["sen_train"].sample_ids}
        sen_dev = {by_id[sample_id].sen_writer_id for sample_id in manifests["sen_dev"].sample_ids}
        self.assertTrue(sen_dev)
        self.assertTrue(sen_dev <= sen_train)
        self.assertNotIn("icdar2013_final", manifests)

    def test_manifest_fingerprint_is_order_independent_but_content_sensitive(self) -> None:
        first = _samples()[:3]
        self.assertEqual(manifest_fingerprint(first), manifest_fingerprint(list(reversed(first))))
        changed = [*first]
        changed[0] = replace(changed[0], transcription="改")
        self.assertNotEqual(manifest_fingerprint(first), manifest_fingerprint(changed))

    def test_inventory_reads_supported_members_and_excludes_icdar_from_fit_samples(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary) / "raw"
            char_train = root / "HWDB1.0" / "train" / "characters.zip"
            char_test = root / "HWDB1.0" / "test" / "characters.zip"
            lines = root / "HWDB2.0" / "train" / "lines.zip"
            final = root / "ICDAR2013" / "test" / "final.zip"
            for path in (char_train, char_test, lines, final):
                path.parent.mkdir(parents=True, exist_ok=True)
            with ZipFile(char_train, "w", ZIP_DEFLATED) as archive:
                archive.writestr("001-f.gnt", gnt_record())
            with ZipFile(char_test, "w", ZIP_DEFLATED) as archive:
                archive.writestr("002-t.gnt", gnt_record(b"\xb0\xa2"))
            page = dgrl_page([{
                "tags": [b"\xb0\xa1", b"\xff\xff"], "top": 0, "left": 0,
                "height": 2, "width": 3, "pixels": b"\x00\x40\xff\x00\x80\xff",
            }])
            with ZipFile(lines, "w", ZIP_DEFLATED) as archive:
                archive.writestr("001-P16.dgrl", page)
            with ZipFile(final, "w", ZIP_DEFLATED) as archive:
                archive.writestr("test.txt", "final evaluation only")

            samples = list(iter_dataset_samples(root))
            self.assertEqual(len(samples), 3)
            self.assertEqual({sample.source_partition for sample in samples if sample.data_level == "character"}, {"train", "test"})
            line = next(sample for sample in samples if sample.data_level == "line")
            self.assertEqual(line.transcription, "啊" + "\ufff0")
            self.assertEqual(line.source_format, "DGRL")
            bounded = list(iter_dataset_samples(
                root, max_samples=2, sample_caps={"character": 1, "line": 1}
            ))
            self.assertEqual({sample.data_level for sample in bounded}, {"character", "line"})
            archives = inventory_source_archives(root)
            self.assertEqual(len(archives), 4)
            self.assertEqual({archive.source_dataset for archive in archives}, {"HWDB1.0", "HWDB2.0", "ICDAR2013"})
            self.assertTrue(all(len(archive.sha256) == 64 for archive in archives))

    def test_inventory_and_samples_accept_extracted_gnt_and_dgrl_files(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary) / "raw"
            character = root / "HWDB1.0" / "train" / "001-f.gnt"
            line = root / "HWDB2.0" / "train" / "001-P16.dgrl"
            final = root / "ICDAR2013" / "test" / "final.dgrl"
            for path in (character, line, final):
                path.parent.mkdir(parents=True, exist_ok=True)
            character.write_bytes(gnt_record())
            page = dgrl_page([{
                "tags": [b"\xb0\xa1", b"\xff\xff"], "top": 0, "left": 0,
                "height": 2, "width": 3, "pixels": b"\x00\x40\xff\x00\x80\xff",
            }])
            line.write_bytes(page)
            final.write_bytes(page)

            samples = list(iter_dataset_samples(root))
            inventory = inventory_source_archives(root)

        self.assertEqual({sample.data_level for sample in samples}, {"character", "line"})
        self.assertEqual(len(samples), 2)
        self.assertEqual(next(sample for sample in samples if sample.data_level == "character").member_path, "")
        self.assertEqual({item.format for item in inventory}, {"GNT", "DGRL"})
        self.assertEqual(len(inventory), 3)

    def test_extracted_gnt_empty_records_are_manifested_as_exclusions(self) -> None:
        with TemporaryDirectory() as temporary:
            source = Path(temporary) / "HWDB1.0" / "train" / "001-f.gnt"
            source.parent.mkdir(parents=True)
            empty = struct.pack("<I", 10) + bytes.fromhex("dca6") + struct.pack("<HH", 0, 0)
            source.write_bytes(empty + gnt_record())

            samples = list(iter_dataset_samples(temporary))

        self.assertEqual(len(samples), 2)
        excluded = next(sample for sample in samples if sample.status != "ok")
        valid = next(sample for sample in samples if sample.status == "ok")
        self.assertEqual(excluded.record_offset, 0)
        self.assertEqual(excluded.exclusion_reason, "zero-sized GNT image (0x0)")
        self.assertEqual((excluded.width, excluded.height), (0, 0))
        self.assertEqual(valid.record_offset, 10)

    def test_zipped_gnt_empty_records_are_manifested_as_exclusions(self) -> None:
        with TemporaryDirectory() as temporary:
            archive_path = Path(temporary) / "HWDB1.2" / "test" / "characters.zip"
            archive_path.parent.mkdir(parents=True)
            empty = struct.pack("<I", 10) + bytes.fromhex("dca6") + struct.pack("<HH", 0, 0)
            with ZipFile(archive_path, "w", ZIP_DEFLATED) as archive:
                archive.writestr("767-f.gnt", empty + gnt_record())

            samples = list(iter_dataset_samples(temporary))

        self.assertEqual(len(samples), 2)
        excluded = next(sample for sample in samples if sample.status == "excluded")
        valid = next(sample for sample in samples if sample.status == "ok")
        self.assertEqual(excluded.sample_id, "HWDB1.2/test/characters.zip::767-f.gnt@000000000000")
        self.assertEqual(valid.record_offset, 10)


if __name__ == "__main__":
    unittest.main()
