"""Tests for bounded archive/member and frame readers."""

from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

try:
    import numpy as np
except ImportError:
    np = None

try:
    from lab3.chinese.data.readers import FrameReader, MemberCache, ReaderError
except ImportError:
    FrameReader = MemberCache = ReaderError = None

from fixtures import dgrl_page, gnt_record


class ReaderTests(unittest.TestCase):
    @unittest.skipIf(MemberCache is None, "reader module unavailable")
    def test_member_cache_evicts_old_entries_to_respect_byte_limit(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive_path = root / "data.zip"
            with ZipFile(archive_path, "w", ZIP_DEFLATED) as archive:
                archive.writestr("first.bin", b"1234")
                archive.writestr("second.bin", b"5678")
            cache = MemberCache(root / "cache", max_bytes=4)
            self.assertEqual(cache.read_member(archive_path, "first.bin"), b"1234")
            self.assertEqual(cache.read_member(archive_path, "second.bin"), b"5678")
            self.assertEqual(sum(path.stat().st_size for path in (root / "cache").glob("*.member")), 4)

    @unittest.skipIf(MemberCache is None, "reader module unavailable")
    def test_member_larger_than_limit_is_rejected_before_reading(self) -> None:
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive_path = root / "data.zip"
            with ZipFile(archive_path, "w", ZIP_DEFLATED) as archive:
                archive.writestr("large.bin", b"12345")
            cache = MemberCache(root / "cache", max_bytes=4)
            with self.assertRaises(ReaderError):
                cache.read_member(archive_path, "large.bin")

    @unittest.skipIf(np is None or FrameReader is None, "NumPy/Pillow or reader module unavailable")
    def test_frame_reader_resolves_archive_offset_and_caches_aligned_frames(self) -> None:
        from lab3.chinese.data.manifest import iter_dataset_samples

        with TemporaryDirectory() as temporary:
            root = Path(temporary) / "raw"
            archive_path = root / "HWDB1.0" / "train" / "chars.zip"
            archive_path.parent.mkdir(parents=True)
            with ZipFile(archive_path, "w", ZIP_DEFLATED) as archive:
                archive.writestr("001-f.gnt", gnt_record())
            sample = next(iter_dataset_samples(root))
            reader = FrameReader(root, [sample], cache_root=Path(temporary) / "cache")
            first = reader.read_frames(sample.sample_id)
            second = reader.read_frames(sample.sample_id)
            self.assertEqual(first.preprocessing_hash, second.preprocessing_hash)
            self.assertEqual(first.sequence_length, len(first.frame_indices))
            self.assertEqual(first.cnn_frames.shape[0], first.gmm_frames.shape[0])
            self.assertEqual(first.cnn_frames.shape[1:], (1, 48, 48))
            self.assertEqual(first.gmm_frames.shape[1:], (64, 32))

    @unittest.skipIf(np is None or FrameReader is None, "NumPy/Pillow or reader module unavailable")
    def test_frame_reader_reads_extracted_gnt_and_dgrl_sources(self) -> None:
        from lab3.chinese.data.manifest import iter_dataset_samples

        with TemporaryDirectory() as temporary:
            root = Path(temporary) / "raw"
            character_path = root / "HWDB1.0" / "train" / "001-f.gnt"
            line_path = root / "HWDB2.0" / "train" / "001-P16.dgrl"
            character_path.parent.mkdir(parents=True)
            line_path.parent.mkdir(parents=True)
            character_path.write_bytes(gnt_record())
            pixels = bytearray([255] * (80 * 24))
            for y in range(6, 18):
                for x in range(12, 68):
                    pixels[y * 80 + x] = 0
            line_path.write_bytes(dgrl_page([{
                "tags": [b"\xb0\xa1"], "top": 0, "left": 0,
                "height": 24, "width": 80, "pixels": bytes(pixels),
            }], page_width=80, page_height=24))
            samples = list(iter_dataset_samples(root))
            reader = FrameReader(root, samples, cache_root=Path(temporary) / "cache")

            for sample in samples:
                frames = reader.read_frames(sample.sample_id)
                self.assertEqual(frames.cnn_frames.shape[0], frames.gmm_frames.shape[0])
                self.assertEqual(frames.cnn_frames.shape[0], len(frames.frame_indices))


if __name__ == "__main__":
    unittest.main()
