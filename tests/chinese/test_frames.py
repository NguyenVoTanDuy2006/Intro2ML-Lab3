"""Behavioral tests for synchronized GMM and CNN frame extraction."""

from __future__ import annotations

import unittest

try:
    import numpy as np
except ImportError:
    np = None

try:
    from lab3.chinese.data import frames as frames_module
except ImportError:
    frames_module = None


class FrameExtractionTests(unittest.TestCase):
    def test_frame_extractor_is_available(self) -> None:
        self.assertIsNotNone(frames_module)
        self.assertTrue(callable(getattr(frames_module, "build_frame_plan", None)))

    @unittest.skipIf(
        np is None or frames_module is None or not callable(getattr(frames_module, "build_frame_plan", None)),
        "frame dependencies or implementation are unavailable",
    )
    def test_gmm_and_cnn_branches_share_valid_frame_indices(self) -> None:
        image = np.full((18, 42), 255, dtype=np.uint8)
        image[4:14, 8:34] = 0
        plan = frames_module.build_frame_plan(image, data_level="line")

        self.assertEqual(plan.status, "ok")
        self.assertEqual(plan.cnn_frames.shape[0], plan.gmm_frames.shape[0])
        self.assertEqual(plan.cnn_frames.shape[0], len(plan.frame_indices))
        self.assertEqual(tuple(plan.cnn_frames.shape[1:]), (1, 48, 48))
        self.assertEqual(tuple(plan.gmm_frames.shape[1:]), (64, 32))
        self.assertEqual(plan.cnn_frames.dtype, np.float32)

    @unittest.skipIf(
        np is None or frames_module is None or not callable(getattr(frames_module, "build_frame_plan", None)),
        "frame dependencies or implementation are unavailable",
    )
    def test_empty_ink_returns_an_explicit_no_ink_plan(self) -> None:
        image = np.full((12, 24), 255, dtype=np.uint8)
        plan = frames_module.build_frame_plan(image, data_level="line")

        self.assertEqual(plan.status, "no_ink")
        self.assertEqual(plan.cnn_frames.shape, (0, 1, 48, 48))
        self.assertEqual(plan.gmm_frames.shape, (0, 64, 32))
        self.assertEqual(len(plan.frame_indices), 0)


if __name__ == "__main__":
    unittest.main()
