from __future__ import annotations

import unittest

from lab3.chinese.evaluation.evaluate import (
    EvaluationError,
    compare_prediction_sets,
    evaluate_predictions,
)


class EvaluationProtocolTests(unittest.TestCase):
    def test_aggregates_corpus_cer_and_requires_exact_fixed_line_set(self) -> None:
        records = [
            {"line_id": "a", "reference": "甲乙", "prediction": "甲", "writer_id": "w1"},
            {"line_id": "b", "reference": "丙", "prediction": "丁", "writer_id": "w2"},
        ]
        result = evaluate_predictions(
            records,
            protocol="casia_dev",
            expected_line_ids=["a", "b"],
            manifest_hash="dev-hash",
            checkpoint_hash="model-hash",
        )
        self.assertEqual(result["reference_characters"], 3)
        self.assertEqual(result["deletions"], 1)
        self.assertEqual(result["substitutions"], 1)
        self.assertAlmostEqual(result["cer_percent"], 200 / 3)
        self.assertEqual(result["line_ids"], ["a", "b"])
        with self.assertRaises(EvaluationError):
            evaluate_predictions(
                records[:1], protocol="casia_dev", expected_line_ids=["a", "b"]
            )

    def test_full_icdar_requires_explicit_permission_and_locked_checkpoint(self) -> None:
        records = [{"line_id": "i1", "reference": "字", "prediction": "字"}]
        with self.assertRaises(EvaluationError):
            evaluate_predictions(records, protocol="icdar2013_full", expected_line_ids=["i1"])
        result = evaluate_predictions(
            records,
            protocol="icdar2013_full",
            expected_line_ids=["i1"],
            allow_test_evaluation=True,
            checkpoint_locked=True,
            manifest_hash="icdar-hash",
            checkpoint_hash="locked-checkpoint",
        )
        self.assertEqual(result["protocol"], "icdar2013_full")
        self.assertEqual(result["cer_percent"], 0.0)

    def test_support_query_rejects_support_lines_and_overlap(self) -> None:
        records = [
            {"line_id": "q1", "reference": "甲", "prediction": "甲", "role": "query"},
        ]
        result = evaluate_predictions(
            records,
            protocol="writer_support_query",
            expected_line_ids=["q1"],
            support_line_ids=["s1"],
            manifest_hash="support-query-hash",
            checkpoint_hash="m2-hash",
        )
        self.assertEqual(result["line_ids"], ["q1"])
        with self.assertRaises(EvaluationError):
            evaluate_predictions(
                [records[0] | {"line_id": "s1"}],
                protocol="writer_support_query",
                expected_line_ids=["s1"],
                support_line_ids=["s1"],
            )
        with self.assertRaises(EvaluationError):
            evaluate_predictions(
                [records[0] | {"role": "support"}],
                protocol="writer_support_query",
                expected_line_ids=["q1"],
                support_line_ids=["s1"],
            )

    def test_comparison_requires_same_protocol_and_exact_line_ids(self) -> None:
        base = {
            "protocol": "casia_dev",
            "line_ids": ["a", "b"],
            "cer_percent": 5.0,
            "manifest_hash": "dev",
            "checkpoint_hash": "c1",
        }
        rows = compare_prediction_sets({"M2": base, "FAST": base | {"checkpoint_hash": "c2"}})
        self.assertEqual([row["model"] for row in rows], ["FAST", "M2"])
        with self.assertRaises(EvaluationError):
            compare_prediction_sets({"M2": base, "FAST": base | {"line_ids": ["a"]}})
        with self.assertRaises(EvaluationError):
            compare_prediction_sets({"M2": base, "FAST": base | {"protocol": "icdar2013_full"}})


if __name__ == "__main__":
    unittest.main()
