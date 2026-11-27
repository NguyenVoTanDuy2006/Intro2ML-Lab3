"""SEN stage-runner checks for the full writer-class contract."""

from __future__ import annotations

import unittest

from lab3.chinese.data.manifest import Sample, StageManifest
from lab3.chinese.training.sen_runner import SENTrainingError, SENTrainingRunner


def _sample(sample_id: str, writer: int) -> Sample:
    return Sample(
        sample_id=sample_id, source_dataset="HWDB2.0", source_partition="train",
        member_path="001-P16.dgrl", record_offset=None, line_index=0,
        data_level="line", transcription="你好", raw_tags=("c4e3", "bac3"),
        canonical_writer_id=f"writer:{writer}", writer_id=str(writer),
        sen_writer_id=writer, width=48, height=24,
    )


class SENStageRunnerTests(unittest.TestCase):
    def test_full_training_requires_the_published_1836_writer_classes(self) -> None:
        samples = [_sample("train-0", 0), _sample("train-1", 1),
                   _sample("dev-0", 0), _sample("dev-1", 1)]
        manifests = {
            "sen_train": StageManifest("sen_train", "core", "train", ("train-0", "train-1"),
                                        "train-hash", "source-hash", 42, {"line": 2}, {}),
            "sen_dev": StageManifest("sen_dev", "core", "dev", ("dev-0", "dev-1"),
                                      "dev-hash", "source-hash", 42, {"line": 2}, {}),
        }
        config = {
            "mode": "train", "seed": 42, "device": "cpu", "artifact_root": ".",
            "budget": {"max_writer_samples": -1}, "sen": {},
        }
        runner = SENTrainingRunner(config, samples=samples, stage_manifests=manifests,
                                   frame_reader=object())
        with self.assertRaisesRegex(SENTrainingError, "1,836 writer classes"):
            runner._prepare_run()


if __name__ == "__main__":
    unittest.main()
