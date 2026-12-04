"""Load and validate Chinese HTR run profiles."""

from __future__ import annotations

import math
import os
import tomllib
from pathlib import Path
from typing import Any, Mapping


class ConfigError(ValueError):
    """Raised when a run profile is malformed or unsafe to execute."""


_MODES = {"smoke", "preflight", "pilot", "train", "evaluate"}
_SCOPES = {"core", "ablation", "optional"}
_FUSION_STRATEGIES = {"without_global", "connection_1", "connection_2"}
_LOCAL_CONTEXTS = {"full_window", "three_point"}


def load_config(
    path: str | Path,
    *,
    environ: Mapping[str, str] | None = None,
    purpose: str = "training",
) -> dict[str, Any]:
    """Load a TOML profile for training or data preparation and validate it.

    Relative source, data, and artifact paths resolve from the repository/bundle
    root when the profile is under ``configs/chinese`` and from the profile's
    directory otherwise. Data-preparation runs take their mode from the profile
    name, so the ``full`` profile means full-corpus preparation without granting
    permission to train a full model.
    """
    if purpose not in {"training", "data_preparation"}:
        raise ConfigError(f"Unsupported config purpose: {purpose!r}")

    config_path = Path(path).expanduser().resolve()
    try:
        with config_path.open("rb") as profile_file:
            config = tomllib.load(profile_file)
    except FileNotFoundError as exc:
        raise ConfigError(f"Run profile not found: {config_path}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"Invalid TOML in {config_path}: {exc}") from exc

    if not isinstance(config, dict):
        raise ConfigError("Run profile must contain a TOML table")

    environment = os.environ if environ is None else environ
    if purpose == "training" and "LAB3_MODE" in environment:
        config["mode"] = environment["LAB3_MODE"]
    elif purpose == "data_preparation":
        profile = config.get("profile")
        if profile not in {"smoke", "preflight", "pilot", "full"}:
            raise ConfigError(f"Unsupported data-preparation profile: {profile!r}")
        config["mode"] = profile
    if "LAB3_CASIA_ROOT" in environment:
        config["data_root"] = environment["LAB3_CASIA_ROOT"]
    if "LAB3_ARTIFACT_ROOT" in environment:
        config["artifact_root"] = environment["LAB3_ARTIFACT_ROOT"]

    _validate_config(config, purpose=purpose)

    profile_dir = config_path.parent
    if profile_dir.name == "chinese" and profile_dir.parent.name == "configs":
        base_dir = profile_dir.parent.parent
    else:
        base_dir = profile_dir

    config["source_root"] = _resolve_path(config["source_root"], base_dir)
    config["data_root"] = _resolve_path(config["data_root"], config["source_root"])
    config["artifact_root"] = _resolve_path(
        config["artifact_root"], config["source_root"]
    )
    return config


def _validate_config(config: dict[str, Any], *, purpose: str = "training") -> None:
    if purpose not in {"training", "data_preparation"}:
        raise ConfigError(f"Unsupported config purpose: {purpose!r}")

    required = ("mode", "scope", "stage", "seed", "source_root", "data_root", "artifact_root")
    missing = [key for key in required if key not in config]
    if missing:
        raise ConfigError(f"Missing required run-profile fields: {', '.join(missing)}")

    valid_modes = _MODES | ({"full"} if purpose == "data_preparation" else set())
    if config["mode"] not in valid_modes:
        raise ConfigError(f"Unsupported mode: {config['mode']!r}")
    if config["scope"] not in _SCOPES:
        raise ConfigError(f"Unsupported scope: {config['scope']!r}")
    if not isinstance(config["stage"], str) or not config["stage"].strip():
        raise ConfigError("stage must be a non-empty string")
    if isinstance(config["seed"], bool) or not isinstance(config["seed"], int):
        raise ConfigError("seed must be an integer")

    num_workers = config.get("num_workers", 1)
    if isinstance(num_workers, bool) or not isinstance(num_workers, int) or num_workers < 0:
        raise ConfigError("num_workers must be a non-negative integer")

    for path_key in ("source_root", "data_root", "artifact_root"):
        if not isinstance(config[path_key], str) or not config[path_key].strip():
            raise ConfigError(f"{path_key} must be a non-empty path")

    budget = config.get("budget")
    if not isinstance(budget, dict):
        raise ConfigError("budget must be a TOML table")
    for key in ("max_samples", "max_lines", "max_frames", "max_writer_samples"):
        value = budget.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < -1:
            raise ConfigError(f"budget.{key} must be a non-negative integer or -1")
        full_preparation = purpose == "data_preparation" and config["mode"] == "full"
        if value == -1 and config["mode"] != "train" and not full_preparation:
            raise ConfigError(f"budget.{key} may be uncapped only in train mode")

    for key in ("max_ram_fraction", "max_vram_fraction"):
        value = budget.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ConfigError(f"budget.{key} must be a number in (0, 1]")
        if not math.isfinite(value) or not 0 < value <= 1:
            raise ConfigError(f"budget.{key} must be a number in (0, 1]")

    session_seconds = budget.get("max_session_seconds")
    if isinstance(session_seconds, bool) or not isinstance(session_seconds, int) or session_seconds <= 0:
        raise ConfigError("budget.max_session_seconds must be a positive integer")

    disk_reserve = budget.get("min_free_disk_gb")
    if isinstance(disk_reserve, bool) or not isinstance(disk_reserve, (int, float)) or disk_reserve < 0:
        raise ConfigError("budget.min_free_disk_gb must be a non-negative number")

    allow_full_run = config.get("allow_full_run", False)
    if not isinstance(allow_full_run, bool):
        raise ConfigError("allow_full_run must be a boolean")
    if purpose == "training" and config["mode"] == "train" and (
        not allow_full_run or not isinstance(config.get("pilot_report"), str) or not config["pilot_report"].strip()
    ):
        raise ConfigError(
            "Full training is locked; set allow_full_run and provide a reviewed pilot_report"
        )

    fast = config.get("fast", {})
    if not isinstance(fast, dict):
        raise ConfigError("fast must be a TOML table")
    if fast:
        if fast.get("fusion_strategy") not in _FUSION_STRATEGIES:
            raise ConfigError(f"Unsupported FAST fusion strategy: {fast.get('fusion_strategy')!r}")
        tau = fast.get("tau")
        if isinstance(tau, bool) or not isinstance(tau, int) or not 0 <= tau <= 3:
            raise ConfigError("fast.tau must be an integer from 0 through 3")
        if fast.get("local_context") not in _LOCAL_CONTEXTS:
            raise ConfigError(f"Unsupported FAST local context: {fast.get('local_context')!r}")
        if fast.get("boundary") != "replicate":
            raise ConfigError("fast.boundary must be 'replicate'")
        target_epochs = fast.get("target_epochs", 1)
        if isinstance(target_epochs, bool) or not isinstance(target_epochs, int) or target_epochs not in {1, 2}:
            raise ConfigError("fast.target_epochs must be 1 (E13) or 2 (E14 continuation)")
        session_epochs = fast.get("epochs_this_session", target_epochs)
        if isinstance(session_epochs, bool) or not isinstance(session_epochs, int) or session_epochs <= 0:
            raise ConfigError("fast.epochs_this_session must be a positive integer")
        physical_frames = fast.get("physical_batch_frames", 32)
        if isinstance(physical_frames, bool) or not isinstance(physical_frames, int) or physical_frames <= 0:
            raise ConfigError("fast.physical_batch_frames must be a positive integer")
        for key in ("learning_rate", "gradient_clip_norm"):
            value = fast.get(key, 0.001 if key == "learning_rate" else 5.0)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                raise ConfigError(f"fast.{key} must be a finite positive number")
        for key in ("momentum", "weight_decay"):
            value = fast.get(key, 0.9 if key == "momentum" else 0.5)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ConfigError(f"fast.{key} must be a finite non-negative number")

    sen = config.get("sen", {})
    if not isinstance(sen, dict):
        raise ConfigError("sen must be a TOML table")
    if sen and sen.get("decay_unit") not in {"valid_frames_seen", "images_seen"}:
        raise ConfigError("sen.decay_unit must be 'valid_frames_seen' or 'images_seen'")


def _resolve_path(value: str, base_dir: Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()
