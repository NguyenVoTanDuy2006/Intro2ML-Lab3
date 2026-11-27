"""Behavioral tests for CASIA DGRL page and line parsing."""

from __future__ import annotations

import unittest

from fixtures import dgrl_page

try:
    from lab3.chinese.data import dgrl as dgrl_module
except ImportError:
    dgrl_module = None


def sample_page() -> bytes:
    return dgrl_page(
        [
            {
                "tags": [b"\xb0\xa1", b"\xff\xff"],
                "top": 5,
                "left": 9,
                "height": 2,
                "width": 3,
                "pixels": b"\x00\x01\xff\xfe\x00\xff",
            }
        ],
        page_width=64,
        page_height=32,
    )


class DGRLParserTests(unittest.TestCase):
    def test_dgrl_parser_is_available(self) -> None:
        self.assertIsNotNone(dgrl_module)
        self.assertTrue(callable(getattr(dgrl_module, "parse_dgrl", None)))

    @unittest.skipIf(
        dgrl_module is None or not callable(getattr(dgrl_module, "parse_dgrl", None)),
        "DGRL parser has not been implemented",
    )
    def test_header_tags_coordinates_bitmap_and_raw_garbage_are_preserved(self) -> None:
        page = dgrl_module.parse_dgrl(sample_page())

        self.assertEqual(page.format_code, "DGRL")
        self.assertEqual((page.width, page.height), (64, 32))
        self.assertEqual(page.code_type, "GB")
        self.assertEqual(page.code_length, 2)
        self.assertEqual(len(page.lines), 1)
        line = page.lines[0]
        self.assertEqual((line.line_index, line.top, line.left), (0, 5, 9))
        self.assertEqual((line.height, line.width), (2, 3))
        self.assertEqual(line.raw_tags, (b"\xb0\xa1", b"\xff\xff"))
        self.assertEqual(line.decoded_tags, ("啊", None))
        self.assertEqual(line.raw_garbage, (False, True))
        self.assertEqual(line.pixels, b"\x00\x01\xff\xfe\x00\xff")

    @unittest.skipIf(dgrl_module is None, "DGRL parser has not been implemented")
    def test_zero_padded_ascii_tag_does_not_add_nul_to_transcription(self) -> None:
        source = dgrl_page(
            [{"tags": [b"2\x00"], "top": 0, "left": 0, "height": 1,
              "width": 2, "pixels": b"\x00\xff"}],
        )
        line = dgrl_module.parse_dgrl(source).lines[0]
        self.assertEqual(line.decoded_tags, ("2",))
        self.assertEqual(line.raw_tags, (b"2\x00",))

    @unittest.skipIf(
        dgrl_module is None or not callable(getattr(dgrl_module, "parse_dgrl", None)),
        "DGRL parser has not been implemented",
    )
    def test_casia_archives_using_short_dgr_magic_are_retained_as_a_variant(self) -> None:
        source = dgrl_page(
            [{"tags": [b"\xb0\xa1"], "top": 0, "left": 0, "height": 1,
              "width": 2, "pixels": b"\x00\xff"}],
            format_code=b"DGR",
        )
        self.assertEqual(dgrl_module.parse_dgrl(source).format_code, "DGR")

    @unittest.skipIf(
        dgrl_module is None or not callable(getattr(dgrl_module, "parse_dgrl", None)),
        "DGRL parser has not been implemented",
    )
    def test_bad_magic_and_truncated_bitmap_raise_format_errors(self) -> None:
        valid = sample_page()
        bad_magic = b"XXXX" + valid[4:]
        with self.assertRaises(dgrl_module.DGRLFormatError):
            dgrl_module.parse_dgrl(bad_magic)
        with self.assertRaises(dgrl_module.DGRLFormatError):
            dgrl_module.parse_dgrl(valid[:-1])


if __name__ == "__main__":
    unittest.main()
