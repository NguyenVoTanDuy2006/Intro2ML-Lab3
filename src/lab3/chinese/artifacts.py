"""Stable run provenance and atomically committed JSON artifacts."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any


class ArtifactError(ValueError):
    """Raised when an artifact is corrupt or incompatible with its consumer."""


def stable_fingerprint(value: Any) -> str:
    """Return a SHA-256 digest of canonical JSON-compatible data."""
    canonical = json.dumps(
        _json_compatible(value),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def build_run_manifest(
    config: Mapping[str, Any],
    *,
    stage: str,
    source_revision: str,
    environment: Mapping[str, Any],
    input_hashes: Mapping[str, str],
    budget: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a reproducible, planned run manifest from resolved inputs."""
    if not stage.strip():
        raise ValueError("stage must be non-empty")

    normalized_config = _json_compatible(config)
    config_hash = stable_fingerprint(normalized_config)
    identity = {
        "scope": config.get("scope"),
        "mode": config.get("mode"),
        "stage": stage,
        "config_hash": config_hash,
        "source_revision": source_revision,
        "seed": config.get("seed"),
        "input_hashes": dict(input_hashes),
    }
    run_hash = stable_fingerprint(identity)
    return {
        "schema_version": 1,
        "run_id": f"{stage}-{run_hash[:16]}",
        "scope": config.get("scope"),
        "mode": config.get("mode"),
        "stage": stage,
        "variant": _json_compatible(config.get("fast", {})),
        "config": normalized_config,
        "config_hash": config_hash,
        "source_revision": source_revision,
        "environment": _json_compatible(environment),
        "seed": config.get("seed"),
        "input_hashes": _json_compatible(input_hashes),
        "budget": _json_compatible(budget),
        "status": "planned",
    }


def write_json_artifact(
    path: str | Path,
    payload: Any,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically write a checksummed artifact envelope to ``path``."""
    artifact_path = Path(path)
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    envelope = {
        "schema_version": 1,
        "metadata": _json_compatible(metadata or {}),
        "payload_sha256": stable_fingerprint(payload),
        "payload": _json_compatible(payload),
    }
    serialized = json.dumps(
        envelope,
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).encode("utf-8")

    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{artifact_path.name}.",
            suffix=".tmp",
            dir=artifact_path.parent,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            temp_file.write(serialized)
            temp_file.flush()
            os.fsync(temp_file.fileno())
        os.replace(temp_path, artifact_path)
        temp_path = None
        _fsync_directory(artifact_path.parent)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return artifact_path


def load_json_artifact(
    path: str | Path,
    *,
    expected_metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Load an artifact after checking its checksum and compatibility fields."""
    artifact_path = Path(path)
    try:
        envelope = json.loads(artifact_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Cannot read artifact {artifact_path}: {exc}") from exc

    if not isinstance(envelope, dict) or envelope.get("schema_version") != 1:
        raise ArtifactError(f"Unsupported artifact schema in {artifact_path}")
    payload = envelope.get("payload")
    if stable_fingerprint(payload) != envelope.get("payload_sha256"):
        raise ArtifactError(f"Artifact payload checksum mismatch: {artifact_path}")

    metadata = envelope.get("metadata")
    if not isinstance(metadata, dict):
        raise ArtifactError(f"Artifact metadata is malformed: {artifact_path}")
    for key, expected_value in (expected_metadata or {}).items():
        if metadata.get(key) != _json_compatible(expected_value):
            raise ArtifactError(
                f"Artifact metadata mismatch for {key!r}: "
                f"expected {expected_value!r}, found {metadata.get(key)!r}"
            )
    return envelope


def _json_compatible(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _json_compatible(dataclasses.asdict(value))
    if isinstance(value, Mapping):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_compatible(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_json_compatible(item) for item in value), key=repr)
    return value


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
