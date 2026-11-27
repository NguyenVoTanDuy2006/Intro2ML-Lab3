"""Behavioral tests for run profile loading and validation."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

try:
    from lab3.chinese.config import ConfigError, load_config
except ImportError:
    ConfigError = None  # type: ignore[assignment,misc]
    load_config = None  # type: ignore[assignment]


REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE_PROFILE = REPO_ROOT / "configs" / "chinese" / "smoke.toml"
FULL_PROFILE = REPO_ROOT / "configs" / "chinese" / "full.toml"


class ConfigLoadingTests(unittest.TestCase):
    def test_loader_is_available(self) -> None:
        self.assertIsNotNone(load_config, "the Chinese config loader must be importable")

    @unittest.skipIf(load_config is None, "config loader has not been implemented")
    def test_smoke_profile_loads_expected_defaults(self) -> None:
        config = load_config(SMOKE_PROFILE)

        self.assertEqual(config["mode"], "smoke")
        self.assertEqual(config["seed"], 42)
        self.assertEqual(config["fast"]["tau"], 3)

    @unittest.skipIf(load_config is None, "config loader has not been implemented")
    def test_environment_overrides_data_and_output_roots(self) -> None:
        config = load_config(
            SMOKE_PROFILE,
            environ={
                "LAB3_MODE": "preflight",
                "LAB3_CASIA_ROOT": "/tmp/casia-input",
                "LAB3_ARTIFACT_ROOT": "/tmp/chinese-output",
            },
        )

        self.assertEqual(config["mode"], "preflight")
        self.assertEqual(config["data_root"], Path("/tmp/casia-input"))
        self.assertEqual(config["artifact_root"], Path("/tmp/chinese-output"))

    @unittest.skipIf(load_config is None, "config loader has not been implemented")
    def test_full_training_profile_stays_locked_without_pilot_approval(self) -> None:
        with self.assertRaises(ConfigError):
            load_config(FULL_PROFILE)

    @unittest.skipIf(load_config is None, "config loader has not been implemented")
    def test_full_profile_loads_for_data_preparation_without_unlocking_training(self) -> None:
        config = load_config(
            FULL_PROFILE,
            purpose="data_preparation",
            environ={"LAB3_MODE": "train"},
        )

        self.assertEqual(config["mode"], "full")
        self.assertFalse(config["allow_full_run"])
        self.assertEqual(config["budget"]["max_samples"], -1)

    @unittest.skipIf(load_config is None, "config loader has not been implemented")
    def test_tau_above_three_is_rejected(self) -> None:
        profile_text = SMOKE_PROFILE.read_text(encoding="utf-8").replace(
            "tau = 3", "tau = 4", 1
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            invalid_profile = Path(temp_dir) / "invalid.toml"
            invalid_profile.write_text(profile_text, encoding="utf-8")

            with self.assertRaises(ConfigError):
                load_config(invalid_profile)

    @unittest.skipIf(load_config is None, "config loader has not been implemented")
    def test_fast_target_epochs_above_extended_epoch_is_rejected(self) -> None:
        profile_text = SMOKE_PROFILE.read_text(encoding="utf-8").replace(
            "target_epochs = 1", "target_epochs = 3", 1
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            invalid_profile = Path(temp_dir) / "invalid_fast.toml"
            invalid_profile.write_text(profile_text, encoding="utf-8")
            with self.assertRaisesRegex(ConfigError, "target_epochs"):
                load_config(invalid_profile)


if __name__ == "__main__":
    unittest.main()
