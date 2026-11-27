"""Behavioral tests for CASIA GNT record parsing."""

from __future__ import annotations

import io
import struct
import tempfile
import unittest
import zipfile
from pathlib import Path

from fixtures import gnt_member, gnt_record

try:
    from lab3.chinese.data import gnt as gnt_module
except ImportError:
    gnt_module = None


class GNTParserTests(unittest.TestCase):
    def test_gnt_parser_is_available(self) -> None:
        self.assertIsNotNone(gnt_module)
        self.assertTrue(callable(gnt_module.iter_gnt_records))

    @unittest.skipIf(gnt_module is None, "GNT parser has not been implemented")
    def test_concatenated_records_preserve_offsets_sizes_and_gbk_labels(self) -> None:
        first = gnt_record()
        second = gnt_record(code=b"\xb0\xa2", width=1, height=3, pixels=b"\x01\x02\x03")
        records = list(gnt_module.iter_gnt_records(io.BytesIO(gnt_member(first, second))))

        self.assertEqual(len(records), 2)
        self.assertEqual((records[0].offset, records[0].size), (0, len(first)))
        self.assertEqual(records[0].text, "啊")
        self.assertEqual(records[0].raw_code, b"\xb0\xa1")
        self.assertEqual((records[1].offset, records[1].size), (len(first), len(second)))
        self.assertEqual((records[1].width, records[1].height), (1, 3))
        self.assertEqual(records[1].pixels, b"\x01\x02\x03")

    @unittest.skipIf(gnt_module is None, "GNT parser has not been implemented")
    def test_zero_padded_ascii_code_decodes_as_one_character(self) -> None:
        record = next(gnt_module.iter_gnt_records(io.BytesIO(gnt_record(code=b"2\x00"))))
        self.assertEqual(record.text, "2")
        self.assertEqual(record.raw_code, b"2\x00")

    @unittest.skipIf(gnt_module is None, "GNT parser has not been implemented")
    def test_truncated_record_raises_a_format_error(self) -> None:
        with self.assertRaises(gnt_module.GNTFormatError):
            list(gnt_module.iter_gnt_records(io.BytesIO(gnt_record()[:-1])))

    @unittest.skipIf(gnt_module is None, "GNT parser has not been implemented")
    def test_empty_record_can_be_reported_and_skipped_without_losing_next_offset(self) -> None:
        empty = struct.pack("<I", 10) + bytes.fromhex("dca6") + struct.pack("<HH", 0, 0)
        valid = gnt_record()
        issues = []

        records = list(gnt_module.iter_gnt_records(empty + valid, on_invalid=issues.append))

        self.assertEqual(len(issues), 1)
        self.assertEqual((issues[0].offset, issues[0].size), (0, 10))
        self.assertEqual((issues[0].width, issues[0].height), (0, 0))
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].offset, 10)

    @unittest.skipIf(gnt_module is None, "GNT parser has not been implemented")
    def test_zero_dimension_record_with_payload_mismatch_still_fails(self) -> None:
        malformed = struct.pack("<I", 11) + bytes.fromhex("dca6") + struct.pack("<HH", 0, 0) + b"x"
        issues = []

        with self.assertRaises(gnt_module.GNTFormatError):
            list(gnt_module.iter_gnt_records(malformed, on_invalid=issues.append))

        self.assertEqual(issues, [])

    def test_archive_index_and_stream_reader_are_available(self) -> None:
        self.assertIsNotNone(gnt_module)
        self.assertTrue(callable(getattr(gnt_module, "index_gnt_archive", None)))
        self.assertTrue(callable(getattr(gnt_module, "iter_gnt_archive_records", None)))

    @unittest.skipIf(
        gnt_module is None or not callable(getattr(gnt_module, "index_gnt_archive", None)),
        "GNT archive reader has not been implemented",
    )
    def test_archive_members_are_sorted_and_records_keep_member_offsets(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            archive_path = Path(temp_dir) / "characters.zip"
            with zipfile.ZipFile(archive_path, "w") as archive:
                archive.writestr("writer-b.gnt", gnt_record())
                archive.writestr("notes.txt", b"ignored")
                archive.writestr("writer-a.GNT", gnt_record(code=b"\xb0\xa2"))

            members = gnt_module.index_gnt_archive(archive_path)
            records = list(gnt_module.iter_gnt_archive_records(archive_path))

        self.assertEqual([item.member_path for item in members], ["writer-a.GNT", "writer-b.gnt"])
        self.assertEqual([item.member_path for item in records], ["writer-a.GNT", "writer-b.gnt"])
        self.assertEqual([item.record.offset for item in records], [0, 0])


if __name__ == "__main__":
    unittest.main()
