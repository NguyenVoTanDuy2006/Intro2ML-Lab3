"""Prediction artifact serialization tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from lab3.chinese.evaluation.predictions import write_prediction_records


class PredictionArtifactTests(unittest.TestCase):
    def test_predictions_are_jsonl_and_report_corpus_cer(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "nested" / "predictions.jsonl"
            result = write_prediction_records(path, [
                {"sample_id": "a", "reference": "你好", "prediction": "你号", "status": "decoded"},
                {"sample_id": "b", "reference": "世界", "prediction": "", "status": "failed"},
            ])
            self.assertEqual(result["prediction_count"], 2)
            self.assertEqual(result["decode_failures"], 1)
            self.assertEqual(result["substitutions"], 1)
            self.assertEqual(result["deletions"], 2)
            self.assertEqual(result["reference_characters"], 4)
            self.assertAlmostEqual(result["cer_percent"], 75.0)
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["sample_id"] for row in rows], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
