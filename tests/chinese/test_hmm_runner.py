from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from lab3.chinese.data.manifest import Sample, StageManifest, Vocabulary
from lab3.chinese.data.features import StreamingPCA
from lab3.chinese.training.hmm_runner import HMMStageRunner, HMMStageError, _target_lexical_leaves


class FakeFeatureReader:
    def __init__(self, features: dict[str, np.ndarray]):
        self.features = features

    def read_features(self, sample_id: str):
        values = self.features[sample_id]
        return values, tuple(range(len(values)))


def _sample(sample_id: str, data_level: str, transcription: str) -> Sample:
    return Sample(
        sample_id=sample_id,
        source_dataset="fixture",
        source_partition="train",
        member_path=f"{sample_id}.bin",
        record_offset=0 if data_level == "character" else None,
        line_index=0 if data_level == "line" else None,
        data_level=data_level,
        transcription=transcription,
        raw_tags=(),
        canonical_writer_id="writer-1",
        writer_id="writer-1",
        sen_writer_id=0,
        width=32,
        height=64,
    )


def _manifest(stage: str, sample_ids: tuple[str, ...], *, role="train") -> StageManifest:
    return StageManifest(
        stage=stage,
        scope="core",
        split_role=role,
        sample_ids=sample_ids,
        manifest_hash=f"hash-{stage}",
        source_manifest_hash="source-hash",
        seed=42,
        counts={"line": len(sample_ids)},
        exclusions={},
    )


class HMMStageRunnerTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        root = Path(self.temporary.name)
        self.samples = (
            _sample("line-1", "line", "aa"),
            _sample("line-2", "line", "a"),
        )
        self.features = {
            sample.sample_id: np.random.default_rng(index + 10).normal(
                size=(35 - index * 5, 2)
            ).astype(np.float32)
            for index, sample in enumerate(self.samples)
        }
        self.vocabulary = Vocabulary(("a",), {"a": 0}, {"a": ()}, "vocab-hash")
        self.manifests = {
            "m0_train": _manifest("m0_train", ("line-1", "line-2")),
            "m1_train": _manifest("m1_train", ("line-1", "line-2")),
            "ocr_dev": _manifest("ocr_dev", (), role="dev"),
        }
        self.pca = StreamingPCA(
            mean=np.zeros(2, dtype=np.float32),
            components=np.eye(2, dtype=np.float32),
            eigenvalues=np.ones(2, dtype=np.float32),
            n_samples=100,
            fit_manifest_hash="hash-m0_train",
            fingerprint="fixture-pca",
        )
        self.root = root

    def tearDown(self) -> None:
        self.temporary.cleanup()

    def _runner(self, *, iterations: int, resume: str = "auto") -> HMMStageRunner:
        config = {
            "mode": "smoke",
            "scope": "core",
            "seed": 42,
            "resume": resume,
            "artifact_root": str(self.root / "artifacts"),
            "budget": {
                "max_samples": 8,
                "max_lines": 4,
                "max_frames": -1,
                "max_session_seconds": 120,
            },
            "hmm": {
                "max_em_iterations": iterations,
                "max_mixtures_per_state": 1,
                "state_tying_chunk_pairs": 8,
            },
        }
        return HMMStageRunner(
            config,
            samples=self.samples,
            vocabulary=self.vocabulary,
            stage_manifests=self.manifests,
            feature_reader=FakeFeatureReader(self.features),
            pca=self.pca,
            artifact_root=self.root / "artifacts",
        )

    def test_m0_resume_continues_from_committed_iteration_and_transition_state(self) -> None:
        first = self._runner(iterations=1).run_m0()
        self.assertEqual(first["iteration"], 1)
        checkpoint = self.root / "artifacts" / "smoke" / "m0" / "m0_checkpoint.npz"
        self.assertTrue(checkpoint.is_file())

        resumed = self._runner(iterations=2).run_m0()
        self.assertEqual(resumed["iteration"], 2)
        self.assertEqual(len(resumed["log_likelihood_per_frame"]), 2)
        self.assertGreater(resumed["transition_state_count"], 0)

    def test_m1_ties_states_aligns_frames_and_writes_bounded_shards(self) -> None:
        self._runner(iterations=1).run_m0()
        runner = self._runner(iterations=1)
        report = runner.run_m1()
        self.assertEqual(report["state_map_size"], 25)
        self.assertEqual(report["num_tied_states"], 25)
        self.assertGreater(report["garbage_occupancy"]["line_start"], 0)
        self.assertGreater(report["garbage_occupancy"]["line_end"], 0)

        alignment = runner.align(shard_size=1)
        self.assertEqual(alignment["aligned_samples"], 2)
        self.assertEqual(alignment["failed_samples"], 0)
        self.assertEqual(alignment["frame_count"], sum(len(row) for row in self.features.values()))
        shard_dir = self.root / "artifacts" / "smoke" / "align" / "shards"
        self.assertEqual(len(list(shard_dir.glob("*.npz"))), 2)
        self.assertTrue((self.root / "artifacts" / "smoke" / "align" / "alignment_manifest.jsonl").is_file())

    def test_existing_checkpoint_is_not_silently_overwritten_when_resume_off(self) -> None:
        self._runner(iterations=1).run_m0()
        with self.assertRaises(HMMStageError):
            self._runner(iterations=1, resume="off").run_m0()

    def test_garbage_occupancy_uses_compact_tied_lexical_state_offset(self) -> None:
        runner = self._runner(iterations=1)
        counts = np.arange(25, dtype=np.float64)
        report = runner._garbage_occupancy(counts, lexical_state_count=5)
        self.assertEqual(report["line_start"], float(np.sum(counts[5:10])))
        self.assertEqual(report["line_end"], float(np.sum(counts[10:15])))
        self.assertEqual(report["short_gap"], float(np.sum(counts[15:20])))
        self.assertEqual(report["unknown"], float(np.sum(counts[20:25])))

    def test_dev_decode_writes_prediction_and_corpus_cer_for_fixed_manifest(self) -> None:
        self.manifests["ocr_dev"] = _manifest("ocr_dev", ("line-2",), role="dev")
        runner = self._runner(iterations=1)
        runner.run_m0()
        runner.run_m1()
        report = runner.dev_decode()
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["selected_samples"], 1)
        self.assertEqual(report["reference_characters"], 1)
        self.assertTrue(Path(report["predictions"]).is_file())

    def test_full_vocabulary_target_preserves_published_22080_state_budget(self) -> None:
        lexical_leaves = _target_lexical_leaves(7_356, garbage_class_count=4)
        self.assertEqual(lexical_leaves, 4_412)
        self.assertEqual(5 * lexical_leaves + 20, 22_080)


if __name__ == "__main__":
    unittest.main()
