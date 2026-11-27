"""Behavioral tests for run provenance and committed artifacts."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

try:
    from lab3.chinese.artifacts import (
        ArtifactError,
        build_run_manifest,
        load_json_artifact,
        stable_fingerprint,
        write_json_artifact,
    )
except ImportError:
    ArtifactError = None  # type: ignore[assignment,misc]
    build_run_manifest = None  # type: ignore[assignment]
    load_json_artifact = None  # type: ignore[assignment]
    stable_fingerprint = None  # type: ignore[assignment]
    write_json_artifact = None  # type: ignore[assignment]


class ArtifactTests(unittest.TestCase):
    def test_artifact_contract_is_available(self) -> None:
        self.assertIsNotNone(build_run_manifest)
        self.assertIsNotNone(write_json_artifact)

    @unittest.skipIf(stable_fingerprint is None, "artifact helpers have not been implemented")
    def test_fingerprint_is_stable_for_equivalent_mapping_order(self) -> None:
        first = stable_fingerprint({"seed": 42, "stage": "m0"})
        second = stable_fingerprint({"stage": "m0", "seed": 42})

        self.assertEqual(first, second)
        self.assertNotEqual(first, stable_fingerprint({"seed": 43, "stage": "m0"}))

    @unittest.skipIf(write_json_artifact is None, "artifact helpers have not been implemented")
    def test_atomic_artifact_round_trips_and_checks_its_payload_hash(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            artifact_path = Path(temp_dir) / "states.json"
            write_json_artifact(
                artifact_path,
                {"state_ids": [2, 4, 7]},
                metadata={"stage": "m1", "state_map_hash": "abc"},
            )

            loaded = load_json_artifact(
                artifact_path,
                expected_metadata={"state_map_hash": "abc"},
            )
            self.assertEqual(loaded["payload"], {"state_ids": [2, 4, 7]})
            self.assertEqual(list(Path(temp_dir).iterdir()), [artifact_path])

            tampered = json.loads(artifact_path.read_text(encoding="utf-8"))
            tampered["payload"]["state_ids"].append(9)
            artifact_path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(ArtifactError):
                load_json_artifact(artifact_path)

    @unittest.skipIf(build_run_manifest is None, "artifact helpers have not been implemented")
    def test_run_manifest_captures_config_split_and_environment_provenance(self) -> None:
        manifest = build_run_manifest(
            {
                "mode": "smoke",
                "scope": "core",
                "seed": 42,
                "fast": {"fusion_strategy": "connection_2", "tau": 3},
            },
            stage="fast",
            source_revision="a1b2c3d",
            environment={"python": "3.14"},
            input_hashes={"m1": "state-hash"},
            budget={"max_frames": 512},
        )

        self.assertEqual(manifest["status"], "planned")
        self.assertEqual(manifest["input_hashes"]["m1"], "state-hash")
        self.assertEqual(manifest["source_revision"], "a1b2c3d")
        self.assertEqual(len(manifest["config_hash"]), 64)


if __name__ == "__main__":
    unittest.main()
