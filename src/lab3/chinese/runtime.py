"""Environment inspection and resource-budget checks for HCTR runs."""

from __future__ import annotations

import importlib.metadata
import importlib.util
import math
import os
import platform
import shutil
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


class PreflightError(RuntimeError):
    """Raised when the current environment cannot satisfy a run preflight."""


def collect_runtime(config: Mapping[str, Any]) -> dict[str, Any]:
    """Collect interpreter, package, memory, disk, and accelerator information."""
    artifact_root = Path(config.get("artifact_root", Path.cwd())).expanduser()
    disk_path = _existing_parent(artifact_root)
    disk = shutil.disk_usage(disk_path)
    ram_total, ram_available = _memory_gb()

    versions: dict[str, str | None] = {}
    for import_name, distribution_name in (
        ("numpy", "numpy"),
        ("scipy", "scipy"),
        ("PIL", "Pillow"),
        ("torch", "torch"),
    ):
        versions[import_name] = _distribution_version(distribution_name)

    torch_state = _torch_device_state()
    requested_device = str(config.get("device", "auto"))
    if requested_device == "auto":
        device = "cuda" if torch_state["cuda_available"] else "cpu"
    elif requested_device == "cpu":
        device = "cpu"
    elif requested_device == "cuda" or requested_device.startswith("cuda:"):
        if not torch_state["cuda_available"]:
            raise PreflightError("CUDA was requested, but PyTorch reports no available CUDA device")
        device = requested_device
    else:
        raise PreflightError(f"Unsupported device request: {requested_device!r}")

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "device": device,
        "cuda_available": torch_state["cuda_available"],
        "gpu_name": torch_state["gpu_name"],
        "vram_total_gb": torch_state["vram_total_gb"],
        "vram_available_gb": torch_state["vram_available_gb"],
        "ram_total_gb": ram_total,
        "ram_available_gb": ram_available,
        "free_disk_gb": disk.free / (1024**3),
        "disk_path": str(disk_path.resolve()),
        "artifact_root": str(artifact_root.resolve()),
        "versions": versions,
    }


def validate_budget(
    budget: Mapping[str, Any],
    estimate: Mapping[str, Any],
    capacity: Mapping[str, Any],
) -> dict[str, float]:
    """Reject estimates that violate resource headroom or the session limit."""
    ram_limit = _positive_fraction(budget, "max_ram_fraction")
    vram_limit = _positive_fraction(budget, "max_vram_fraction")
    disk_reserve = _nonnegative(budget, "min_free_disk_gb")
    session_limit = _nonnegative(budget, "max_session_seconds")
    if session_limit <= 0:
        raise PreflightError("max_session_seconds must be positive")

    ram_capacity = _nonnegative(capacity, "ram_gb")
    vram_capacity = _nonnegative(capacity, "vram_gb")
    free_disk = _nonnegative(capacity, "free_disk_gb")
    ram_required = _nonnegative(estimate, "ram_gb")
    vram_required = _nonnegative(estimate, "vram_gb")
    disk_required = _nonnegative(estimate, "disk_gb")
    seconds_required = _nonnegative(estimate, "session_seconds")

    allowed_ram = ram_capacity * ram_limit
    if ram_required > allowed_ram:
        raise PreflightError(
            f"RAM estimate {ram_required:.2f} GiB exceeds {ram_limit:.0%} "
            f"headroom limit {allowed_ram:.2f} GiB"
        )
    allowed_vram = vram_capacity * vram_limit
    if vram_required > allowed_vram:
        raise PreflightError(
            f"VRAM estimate {vram_required:.2f} GiB exceeds {vram_limit:.0%} "
            f"headroom limit {allowed_vram:.2f} GiB"
        )
    if disk_required + disk_reserve > free_disk:
        raise PreflightError(
            f"Disk estimate {disk_required:.2f} GiB plus reserve {disk_reserve:.2f} GiB "
            f"exceeds {free_disk:.2f} GiB free"
        )
    if seconds_required > session_limit:
        raise PreflightError(
            f"Session estimate {seconds_required:.0f}s exceeds limit {session_limit:.0f}s"
        )

    return {
        "ram_fraction": ram_required / ram_capacity if ram_capacity else 0.0,
        "vram_fraction": vram_required / vram_capacity if vram_capacity else 0.0,
        "disk_after_estimate_gb": free_disk - disk_required,
        "session_fraction": seconds_required / session_limit,
    }


def preflight_runtime(
    config: Mapping[str, Any],
    estimates: Mapping[str, Any] | None = None,
    *,
    required_packages: Sequence[str] = (),
) -> dict[str, Any]:
    """Collect the runtime, optionally enforce dependencies and resource estimates."""
    report = collect_runtime(config)
    missing = [name for name in required_packages if importlib.util.find_spec(name) is None]
    report["missing_packages"] = missing
    if missing:
        raise PreflightError(f"Missing runtime dependencies: {', '.join(missing)}")
    if estimates is not None:
        budget = config.get("budget")
        if not isinstance(budget, Mapping):
            raise PreflightError("Run config has no resource budget table")
        capacity = {
            "ram_gb": report["ram_available_gb"],
            "vram_gb": report["vram_available_gb"],
            "free_disk_gb": report["free_disk_gb"],
        }
        report["budget_check"] = validate_budget(budget, estimates, capacity)
    return report


def _distribution_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _torch_device_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "cuda_available": False,
        "gpu_name": None,
        "vram_total_gb": 0.0,
        "vram_available_gb": 0.0,
    }
    if importlib.util.find_spec("torch") is None:
        return state
    try:
        import torch

        if not torch.cuda.is_available():
            return state
        device_index = torch.cuda.current_device()
        props = torch.cuda.get_device_properties(device_index)
        free_bytes, total_bytes = torch.cuda.mem_get_info(device_index)
        state.update(
            cuda_available=True,
            gpu_name=props.name,
            vram_total_gb=total_bytes / (1024**3),
            vram_available_gb=free_bytes / (1024**3),
        )
    except Exception as exc:  # Runtime discovery should report a usable CPU path.
        state["torch_error"] = f"{type(exc).__name__}: {exc}"
    return state


def _memory_gb() -> tuple[float, float]:
    try:
        values: dict[str, int] = {}
        with Path("/proc/meminfo").open(encoding="ascii") as meminfo:
            for line in meminfo:
                key, _, value = line.partition(":")
                if key in {"MemTotal", "MemAvailable"}:
                    values[key] = int(value.split()[0])
        if "MemTotal" in values:
            total = values["MemTotal"] * 1024 / (1024**3)
            available = values.get("MemAvailable", values["MemTotal"]) * 1024 / (1024**3)
            return total, available
    except (OSError, ValueError, IndexError):
        pass

    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        total_pages = os.sysconf("SC_PHYS_PAGES")
        total = page_size * total_pages / (1024**3)
        return total, total
    except (ValueError, OSError, AttributeError):
        return 0.0, 0.0


def _existing_parent(path: Path) -> Path:
    candidate = path
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    return candidate


def _positive_fraction(values: Mapping[str, Any], key: str) -> float:
    value = _nonnegative(values, key)
    if value <= 0 or value > 1:
        raise PreflightError(f"{key} must be in the interval (0, 1]")
    return value


def _nonnegative(values: Mapping[str, Any], key: str) -> float:
    value = values.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PreflightError(f"{key} must be a non-negative number")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise PreflightError(f"{key} must be a non-negative finite number")
    return value
