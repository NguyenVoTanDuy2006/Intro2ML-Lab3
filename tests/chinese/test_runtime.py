"""Behavioral tests for runtime snapshots and resource-budget checks."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

try:
    from lab3.chinese.runtime import PreflightError, collect_runtime, validate_budget
except ImportError:
    PreflightError = None  # type: ignore[assignment,misc]
    collect_runtime = None  # type: ignore[assignment]
    validate_budget = None  # type: ignore[assignment]


class RuntimePreflightTests(unittest.TestCase):
    def test_runtime_contract_is_available(self) -> None:
        self.assertIsNotNone(collect_runtime)
        self.assertIsNotNone(validate_budget)

    @unittest.skipIf(validate_budget is None, "runtime checks have not been implemented")
    def test_ram_and_vram_estimates_preserve_configured_headroom(self) -> None:
        budget = {
            "max_ram_fraction": 0.8,
            "max_vram_fraction": 0.8,
            "min_free_disk_gb": 2.0,
            "max_session_seconds": 1000,
        }
        estimate = {"ram_gb": 6.5, "vram_gb": 1.0, "disk_gb": 3.0, "session_seconds": 100}
        capacity = {"ram_gb": 8.0, "vram_gb": 8.0, "free_disk_gb": 20.0}

        with self.assertRaisesRegex(PreflightError, "RAM"):
            validate_budget(budget, estimate, capacity)

    @unittest.skipIf(validate_budget is None, "runtime checks have not been implemented")
    def test_disk_reserve_and_session_limit_are_enforced(self) -> None:
        budget = {
            "max_ram_fraction": 0.8,
            "max_vram_fraction": 0.8,
            "min_free_disk_gb": 2.0,
            "max_session_seconds": 1000,
        }
        estimate = {"ram_gb": 1.0, "vram_gb": 0.0, "disk_gb": 3.0, "session_seconds": 1200}
        capacity = {"ram_gb": 8.0, "vram_gb": 0.0, "free_disk_gb": 4.5}

        with self.assertRaisesRegex(PreflightError, "Disk"):
            validate_budget(budget, estimate, capacity)
        capacity["free_disk_gb"] = 20.0
        with self.assertRaisesRegex(PreflightError, "Session"):
            validate_budget(budget, estimate, capacity)

    @unittest.skipIf(collect_runtime is None, "runtime checks have not been implemented")
    def test_runtime_snapshot_reports_python_device_and_writable_disk(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            report = collect_runtime({"artifact_root": Path(temp_dir), "device": "cpu"})

        self.assertTrue(report["python_version"].startswith("3."))
        self.assertEqual(report["device"], "cpu")
        self.assertGreater(report["free_disk_gb"], 0)
        self.assertIn("ram_available_gb", report)


if __name__ == "__main__":
    unittest.main()
