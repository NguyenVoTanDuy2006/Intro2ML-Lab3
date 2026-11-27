"""M1/M2/M3 provenance and line-manifest checks for the FAST stage runner."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from lab3.chinese.artifacts import write_json_artifact
from lab3.chinese.data.manifest import Sample, StageManifest, Vocabulary
from lab3.chinese.models.cnn_phmm import CNNPHMM
from lab3.chinese.models.sen import SEN
from lab3.chinese.training.fast_runner import FASTStageRunner, FASTTrainingError
from lab3.chinese.training.fast_matrix import fast_config_hash


def _sample(sample_id: str, writer: int) -> Sample:
    return Sample(
        sample_id=sample_id, source_dataset="HWDB2.0", source_partition="train",
        member_path="writer.dgrl", record_offset=None, line_index=0,
        data_level="line", transcription="你", raw_tags=("c4e3",),
        canonical_writer_id=f"writer:{writer}", writer_id=str(writer),
        sen_writer_id=writer, width=48, height=24,
    )


class FakeAlignmentRunner:
    def __init__(self, alignment_hash: str = "alignment-hash") -> None:
        self._alignment_hash = alignment_hash
        self._alignment_labels = {"train-line": np.asarray([1, 2], dtype=np.int32)}
        self._state_count = 7
        self._state_map = np.arange(25, dtype=np.int64)
        self._state_log_priors = np.log(np.full(7, 1 / 7))
        self._transition_parameters = np.full((7, 3), 1 / 3, dtype=np.float64)

    def _load_m1_artifacts(self) -> None:
        return None


class FASTStageRunnerTests(unittest.TestCase):
    def _make_runner(self, root: Path, *, m2_manifest_hash: str = "m1-hash") -> FASTStageRunner:
        m2_path = root / "m2" / "cnn" / "m2_checkpoint.pt"
        m3_path = root / "m3" / "sen" / "best_checkpoint.pt"
        m2_path.parent.mkdir(parents=True)
        m3_path.parent.mkdir(parents=True)
        torch.save({
            "schema_version": 1, "num_states": 7,
            "data_hash": "m2-data", "config_hash": "m2-config",
            "model_state_dict": CNNPHMM(num_states=7).state_dict(),
        }, m2_path)
        torch.save({
            "schema_version": 1, "num_writers": 2,
            "data_hash": "m3-data", "config_hash": "m3-config",
            "model_state_dict": SEN(num_writers=2).state_dict(),
        }, m3_path)
        write_json_artifact(m2_path.parent / "m2_report.json", {
            "status": "completed", "manifest_hash": m2_manifest_hash,
            "alignment_hash": "alignment-hash", "num_states": 7,
            "checkpoint": "/old/kaggle/working/chinese/smoke/cnn/m2_checkpoint.pt",
            "data_hash": "m2-data", "config_hash": "m2-config",
        })
        write_json_artifact(m3_path.parent / "sen_report.json", {
            "status": "completed", "manifest_hash": "sen-train-hash",
            "dev_manifest_hash": "sen-dev-hash", "num_writers": 2,
            "best_checkpoint": "/old/kaggle/working/chinese/smoke/sen/best_checkpoint.pt",
            "data_hash": "m3-data", "config_hash": "m3-config",
        })
        samples = [
            _sample("train-line", 0), _sample("dev-line", 1),
            _sample("sen-train-extra", 0), _sample("sen-dev-extra", 0),
        ]
        manifests = {
            "m1_train": StageManifest("m1_train", "core", "train", ("train-line", "sen-train-extra"), "m1-hash", "src", 42, {}, {}),
            "fast_train": StageManifest("fast_train", "core", "train", ("train-line",), "fast-hash", "src", 42, {}, {}),
            "ocr_dev": StageManifest("ocr_dev", "core", "dev", ("dev-line",), "ocr-dev-hash", "src", 42, {}, {}),
            "sen_train": StageManifest("sen_train", "core", "train", ("train-line", "sen-train-extra"), "sen-train-hash", "src", 42, {}, {}),
            "sen_dev": StageManifest("sen_dev", "core", "dev", ("sen-dev-extra",), "sen-dev-hash", "src", 42, {}, {}),
        }
        vocabulary = Vocabulary(("你",), {"你": 0}, {"你": ("c4e3",)}, "vocab")
        config = {
            "mode": "smoke", "seed": 42, "device": "cpu", "artifact_root": str(root / "artifacts"),
            "m2_checkpoint": str(m2_path), "m3_checkpoint": str(m3_path),
            "sen": {"num_writers": 2}, "fast": {"fusion_strategy": "connection_2", "tau": 1,
                "local_context": "full_window", "physical_batch_frames": 2},
            "budget": {"max_lines": 8, "max_frames": 64},
        }
        runner = FASTStageRunner(
            config, samples=samples, vocabulary=vocabulary,
            stage_manifests=manifests, frame_reader=object(), artifact_root=root / "artifacts",
        )
        runner.alignment_runner = FakeAlignmentRunner()
        return runner

    def test_prepare_loads_source_models_and_locks_aligned_line_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            runner = self._make_runner(Path(temporary))

            runner._prepare()

            self.assertIsNotNone(runner._model)
            self.assertEqual(runner._train_ids, ("train-line",))
            self.assertEqual(runner._dev_ids, ("dev-line",))
            self.assertEqual(runner._model.backbone.num_states, 7)
            self.assertEqual(runner._source_hashes["m3_num_writers"], 2)
            self.assertEqual(len(runner._data_hash), 64)
            self.assertEqual(len(runner._config_hash), 64)
            self.assertEqual(
                runner._config_hash,
                fast_config_hash(
                    runner.fast_config,
                    m2_hash=runner._source_hashes["m2_hash"],
                    m3_hash=runner._source_hashes["m3_hash"],
                    data_hash=runner._data_hash,
                    state_count=runner.alignment_runner._state_count,
                    source_code_hash=runner._source_code_hash,
                    seed=42,
                    eval_protocol="casia_dev",
                    dev_manifest_hash="ocr-dev-hash",
                ),
            )

    def test_prepare_rejects_source_report_for_different_m1_split(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            runner = self._make_runner(Path(temporary), m2_manifest_hash="wrong-manifest")

            with self.assertRaisesRegex(FASTTrainingError, "different M1 manifest"):
                runner._prepare()


if __name__ == "__main__":
    unittest.main()
