"""FAST ablation identity and paper-comparison contracts."""

from __future__ import annotations

import unittest
from dataclasses import replace

from lab3.chinese.evaluation.reports import build_fast_matrix_report
from lab3.chinese.training.fast_matrix import (
    FastMatrixError,
    expand_fast_matrix,
    select_fast_matrix_jobs,
    validate_fast_matrix,
)


BASE_FAST = {
    "fusion_strategy": "connection_2",
    "tau": 3,
    "local_context": "full_window",
    "boundary": "replicate",
    "learning_rate": 0.001,
    "momentum": 0.9,
    "weight_decay": 0.5,
    "gradient_clip_norm": 5.0,
    "physical_batch_frames": 4,
}


class FASTMatrixTests(unittest.TestCase):
    def _jobs(self):
        return expand_fast_matrix(
            m2_hash="m2-locked", m3_hash="m3-locked", data_hash="lines-locked",
            train_manifest_hash="fast-manifest", dev_manifest_hash="dev-manifest",
            state_count=22_080,
            source_code_hash="code-locked", seed=42, fast_config=BASE_FAST,
            eval_protocol="casia_dev",
        )

    def test_expands_twelve_unique_variants_with_shared_locked_inputs(self) -> None:
        jobs = self._jobs()

        validate_fast_matrix(jobs)

        self.assertEqual(len(jobs), 12)
        self.assertEqual(len({job.run_id for job in jobs}), 12)
        self.assertEqual({job.variant for job in jobs}, {"M4", "M5", "M6"})
        self.assertEqual({job.tau for job in jobs}, {0, 1, 2, 3})
        self.assertTrue(all(job.m2_hash == "m2-locked" for job in jobs))
        self.assertTrue(all(job.m3_hash == "m3-locked" for job in jobs))
        self.assertTrue(all(job.train_manifest_hash == "fast-manifest" for job in jobs))
        extension = [job for job in jobs if job.extended_target_epochs == 2]
        self.assertEqual([(job.variant, job.tau) for job in extension], [("M6", 3)])
        self.assertEqual(self._jobs(), jobs)
        extended_profile = expand_fast_matrix(
            m2_hash="m2-locked", m3_hash="m3-locked", data_hash="lines-locked",
            train_manifest_hash="fast-manifest", dev_manifest_hash="dev-manifest",
            state_count=22_080, source_code_hash="code-locked", seed=42,
            fast_config={**BASE_FAST, "target_epochs": 2, "epochs_this_session": 1},
            eval_protocol="casia_dev",
        )
        self.assertEqual(
            next(job for job in extended_profile if (job.variant, job.tau) == ("M6", 3)).config_hash,
            next(job for job in jobs if (job.variant, job.tau) == ("M6", 3)).config_hash,
        )

    def test_validator_rejects_changed_source_checkpoint_or_duplicate_variant(self) -> None:
        jobs = list(self._jobs())
        jobs[0] = replace(jobs[0], m3_hash="different-M3")
        with self.assertRaisesRegex(FastMatrixError, "share M2/M3"):
            validate_fast_matrix(jobs)

        duplicate = list(self._jobs())
        duplicate[-1] = duplicate[0]
        with self.assertRaisesRegex(FastMatrixError, "exactly once"):
            validate_fast_matrix(duplicate)

    def test_selection_supports_model_family_and_individual_tau(self) -> None:
        jobs = self._jobs()

        self.assertEqual(len(select_fast_matrix_jobs(jobs, "M4")), 4)
        self.assertEqual([(job.variant, job.tau) for job in select_fast_matrix_jobs(jobs, "M6:3")], [("M6", 3)])
        self.assertEqual(select_fast_matrix_jobs(jobs, "none"), ())
        with self.assertRaisesRegex(FastMatrixError, "unknown FAST matrix selection"):
            select_fast_matrix_jobs(jobs, "M7")

    def test_report_keeps_epoch_one_and_extended_epoch_two_as_one_continuation(self) -> None:
        jobs = self._jobs()
        extended = next(job for job in jobs if job.variant == "M6" and job.tau == 3)
        report = {
            "status": "completed", "config_hash": extended.config_hash,
            "fusion_strategy": extended.fusion_strategy, "tau": extended.tau,
            "m2_hash": extended.m2_hash, "m3_hash": extended.m3_hash,
            "data_hash": extended.data_hash, "train_manifest_hash": extended.train_manifest_hash,
            "dev_manifest_hash": extended.dev_manifest_hash,
            "source_code_hash": extended.source_code_hash,
            "eval_protocol": extended.eval_protocol,
            "epoch_reports": [
                {"epoch": 1, "checkpoint": "E13_epoch1.pt",
                 "dev": {"status": "completed", "cer_percent": 8.70}},
                {"epoch": 2, "checkpoint": "E14_epoch2.pt",
                 "dev": {"status": "completed", "cer_percent": 8.49}},
            ],
        }

        result = build_fast_matrix_report(jobs, {extended.config_hash: report})

        rows = [row for row in result["rows"] if row["config_hash"] == extended.config_hash]
        self.assertEqual([(row["epoch"], row["paper_cer_percent"]) for row in rows], [(1, 8.71), (2, 8.51)])
        self.assertAlmostEqual(rows[0]["delta_from_paper_pp"], -0.01)
        self.assertAlmostEqual(rows[1]["delta_from_paper_pp"], -0.02)
        self.assertEqual(rows[0]["checkpoint"], "E13_epoch1.pt")
        self.assertEqual(rows[1]["checkpoint"], "E14_epoch2.pt")
        self.assertEqual(result["expected_variant_count"], 12)

    def test_report_rejects_results_from_different_locked_inputs_or_protocol(self) -> None:
        job = self._jobs()[0]
        report = {
            "config_hash": job.config_hash,
            "m2_hash": "changed-M2", "m3_hash": job.m3_hash,
            "data_hash": job.data_hash, "train_manifest_hash": job.train_manifest_hash,
            "dev_manifest_hash": job.dev_manifest_hash,
            "source_code_hash": job.source_code_hash, "eval_protocol": job.eval_protocol,
            "epoch_reports": [],
        }
        with self.assertRaisesRegex(FastMatrixError, "immutable input"):
            build_fast_matrix_report(self._jobs(), {job.config_hash: report})


if __name__ == "__main__":
    unittest.main()
