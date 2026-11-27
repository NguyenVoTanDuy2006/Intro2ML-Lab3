"""Deterministic FAST ablation identities and shared-input validation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from collections.abc import Mapping, Sequence
from typing import Any

from lab3.chinese.artifacts import stable_fingerprint


class FastMatrixError(ValueError):
    """Raised when FAST matrix variants or their shared inputs are invalid."""


VARIANTS = {
    "M4": "without_global",
    "M5": "connection_1",
    "M6": "connection_2",
}
EXPECTED_VARIANTS = tuple((variant, tau) for variant in VARIANTS for tau in range(4))


@dataclass(frozen=True, slots=True)
class FastMatrixJob:
    """One epoch-1 Table 5 run and its optional E14 continuation identity."""

    variant: str
    fusion_strategy: str
    tau: int
    local_context: str
    boundary: str
    seed: int
    train_manifest_hash: str
    dev_manifest_hash: str
    eval_protocol: str
    m2_hash: str
    m3_hash: str
    data_hash: str
    source_code_hash: str
    state_count: int
    learning_rate: float
    momentum: float
    weight_decay: float
    gradient_clip_norm: float
    physical_batch_frames: int
    config_hash: str
    run_id: str
    target_epochs: int = 1
    extended_target_epochs: int | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def fast_config_hash(
    fast_config: Mapping[str, Any],
    *,
    m2_hash: str,
    m3_hash: str,
    data_hash: str,
    state_count: int,
    source_code_hash: str,
    seed: int,
    eval_protocol: str,
    dev_manifest_hash: str,
) -> str:
    """Hash model/training/eval identity while allowing E13→E14 extension.

    ``target_epochs`` and ``epochs_this_session`` intentionally do not enter the
    hash: changing a run from one completed epoch to a second continuation must
    reuse E13 with the exact same model, data, optimizer, and evaluation inputs.
    """
    strategy = fast_config.get("fusion_strategy", "connection_2")
    variant = {value: key for key, value in VARIANTS.items()}.get(str(strategy))
    if variant is None:
        raise FastMatrixError(f"unsupported FAST fusion strategy: {strategy!r}")
    tau = fast_config.get("tau", 3)
    if isinstance(tau, bool) or not isinstance(tau, int) or not 0 <= tau <= 3:
        raise FastMatrixError("FAST tau must be an integer from zero through three")
    local_context = str(fast_config.get("local_context", "full_window"))
    if local_context not in {"full_window", "three_point"}:
        raise FastMatrixError(f"unsupported FAST local context: {local_context!r}")
    boundary = str(fast_config.get("boundary", "replicate"))
    if boundary != "replicate":
        raise FastMatrixError("FAST boundary handling must be replicate")
    learning_rate = _positive_float(fast_config, "learning_rate", 0.001)
    momentum = _nonnegative_float(fast_config, "momentum", 0.9)
    weight_decay = _nonnegative_float(fast_config, "weight_decay", 0.5)
    gradient_clip_norm = _positive_float(fast_config, "gradient_clip_norm", 5.0)
    physical_batch_frames = _positive_int(fast_config, "physical_batch_frames", 32)
    if state_count <= 0 or seed < 0:
        raise FastMatrixError("state_count must be positive and seed cannot be negative")
    identity = {
        "variant": variant,
        "fusion_strategy": strategy,
        "tau": tau,
        "local_context": local_context,
        "boundary": boundary,
        "learning_rate": learning_rate,
        "momentum": momentum,
        "weight_decay": weight_decay,
        "gradient_clip_norm": gradient_clip_norm,
        "physical_batch_frames": physical_batch_frames,
        "seed": int(seed),
        "data_hash": str(data_hash),
        "m2_hash": str(m2_hash),
        "m3_hash": str(m3_hash),
        "state_count": int(state_count),
        "source_code_hash": str(source_code_hash),
        "eval_protocol": str(eval_protocol),
        "dev_manifest_hash": str(dev_manifest_hash),
    }
    return stable_fingerprint(identity)


def expand_fast_matrix(
    *,
    m2_hash: str,
    m3_hash: str,
    data_hash: str,
    train_manifest_hash: str,
    dev_manifest_hash: str,
    state_count: int,
    source_code_hash: str,
    seed: int,
    fast_config: Mapping[str, Any],
    eval_protocol: str,
) -> tuple[FastMatrixJob, ...]:
    """Expand M4/M5/M6 × tau 0–3 with shared immutable inputs."""
    jobs: list[FastMatrixJob] = []
    for variant, fusion in VARIANTS.items():
        for tau in range(4):
            selected_config = dict(fast_config)
            selected_config.update(fusion_strategy=fusion, tau=tau)
            config_hash = fast_config_hash(
                selected_config,
                m2_hash=m2_hash,
                m3_hash=m3_hash,
                data_hash=data_hash,
                state_count=state_count,
                source_code_hash=source_code_hash,
                seed=seed,
                eval_protocol=eval_protocol,
                dev_manifest_hash=dev_manifest_hash,
            )
            jobs.append(FastMatrixJob(
                variant=variant,
                fusion_strategy=fusion,
                tau=tau,
                local_context=str(selected_config.get("local_context", "full_window")),
                boundary=str(selected_config.get("boundary", "replicate")),
                seed=int(seed),
                train_manifest_hash=str(train_manifest_hash),
                dev_manifest_hash=str(dev_manifest_hash),
                eval_protocol=str(eval_protocol),
                m2_hash=str(m2_hash),
                m3_hash=str(m3_hash),
                data_hash=str(data_hash),
                source_code_hash=str(source_code_hash),
                state_count=int(state_count),
                learning_rate=_positive_float(selected_config, "learning_rate", 0.001),
                momentum=_nonnegative_float(selected_config, "momentum", 0.9),
                weight_decay=_nonnegative_float(selected_config, "weight_decay", 0.5),
                gradient_clip_norm=_positive_float(selected_config, "gradient_clip_norm", 5.0),
                physical_batch_frames=_positive_int(selected_config, "physical_batch_frames", 32),
                config_hash=config_hash,
                run_id=config_hash[:16],
                target_epochs=1,
                extended_target_epochs=2 if variant == "M6" and tau == 3 else None,
            ))
    validate_fast_matrix(jobs)
    return tuple(jobs)


def validate_fast_matrix(jobs: Sequence[FastMatrixJob]) -> dict[str, Any]:
    if len(jobs) != len(EXPECTED_VARIANTS):
        raise FastMatrixError("FAST matrix must contain exactly once each of the 12 M4/M5/M6 × tau variants")
    variant_keys = [(job.variant, job.tau) for job in jobs]
    if len(set(variant_keys)) != len(variant_keys) or set(variant_keys) != set(EXPECTED_VARIANTS):
        raise FastMatrixError("FAST matrix must contain exactly once each of the 12 M4/M5/M6 × tau variants")
    if len({job.run_id for job in jobs}) != len(jobs) or len({job.config_hash for job in jobs}) != len(jobs):
        raise FastMatrixError("FAST matrix run IDs and config hashes must be unique")
    shared_fields = (
        "local_context", "boundary", "seed", "train_manifest_hash", "dev_manifest_hash",
        "eval_protocol", "m2_hash", "m3_hash", "data_hash", "source_code_hash",
        "state_count", "learning_rate", "momentum", "weight_decay",
        "gradient_clip_norm", "physical_batch_frames",
    )
    first = jobs[0]
    for job in jobs[1:]:
        if any(getattr(job, field) != getattr(first, field) for field in shared_fields):
            raise FastMatrixError("FAST matrix must share M2/M3, split, eval protocol, seed, and training settings")
    if any(job.target_epochs != 1 for job in jobs):
        raise FastMatrixError("Table 5 matrix jobs must represent the epoch-1 ablations")
    extended = [job for job in jobs if job.extended_target_epochs is not None]
    if [(job.variant, job.tau, job.extended_target_epochs) for job in extended] != [("M6", 3, 2)]:
        raise FastMatrixError("Only M6 tau=3 has the optional E14 continuation")
    return {
        "variant_count": len(jobs),
        "run_ids_unique": True,
        "config_hashes_unique": True,
        "m2_hash": first.m2_hash,
        "m3_hash": first.m3_hash,
        "train_manifest_hash": first.train_manifest_hash,
        "dev_manifest_hash": first.dev_manifest_hash,
        "eval_protocol": first.eval_protocol,
        "seed": first.seed,
    }


def fast_matrix_summary(jobs: Sequence[FastMatrixJob]) -> dict[str, Any]:
    validation = validate_fast_matrix(jobs)
    return {
        **validation,
        "jobs": [job.as_dict() for job in jobs],
        "extended_continuation": {
            "run_id": next(job.run_id for job in jobs if job.extended_target_epochs == 2),
            "start_epoch": 1,
            "target_epoch": 2,
            "checkpoint": "E13_epoch1.pt",
        },
    }


def select_fast_matrix_jobs(
    jobs: Sequence[FastMatrixJob],
    selection: str | Sequence[str],
) -> tuple[FastMatrixJob, ...]:
    """Select matrix runs by model family, ``M6:3``, run ID, or ``all``."""
    validate_fast_matrix(jobs)
    if isinstance(selection, str):
        tokens = [token.strip() for token in selection.split(",") if token.strip()]
    else:
        tokens = [str(token).strip() for token in selection if str(token).strip()]
    if not tokens or [token.lower() for token in tokens] == ["none"]:
        return ()
    if any(token.lower() == "all" for token in tokens):
        if len(tokens) != 1:
            raise FastMatrixError("'all' cannot be combined with other matrix selections")
        return tuple(jobs)
    selected: dict[str, FastMatrixJob] = {}
    known_ids = {job.run_id: job for job in jobs}
    for token in tokens:
        normalized = token.upper()
        if normalized in VARIANTS:
            matches = [job for job in jobs if job.variant == normalized]
        elif ":" in token:
            variant_text, tau_text = token.split(":", maxsplit=1)
            try:
                key = (variant_text.upper(), int(tau_text))
            except ValueError as exc:
                raise FastMatrixError(f"invalid FAST matrix selection {token!r}") from exc
            matches = [job for job in jobs if (job.variant, job.tau) == key]
        elif token in known_ids:
            matches = [known_ids[token]]
        else:
            raise FastMatrixError(f"unknown FAST matrix selection: {token!r}")
        for job in matches:
            selected[job.run_id] = job
    return tuple(job for job in jobs if job.run_id in selected)


def select_fast_matrix_jobs(
    jobs: Sequence[FastMatrixJob],
    selection: str | Sequence[str],
) -> tuple[FastMatrixJob, ...]:
    """Select matrix runs by model family, ``M6:3``, run ID, or ``all``."""
    validate_fast_matrix(jobs)
    if isinstance(selection, str):
        tokens = [token.strip() for token in selection.split(",") if token.strip()]
    else:
        tokens = [str(token).strip() for token in selection if str(token).strip()]
    if not tokens or [token.lower() for token in tokens] == ["none"]:
        return ()
    if any(token.lower() == "all" for token in tokens):
        if len(tokens) != 1:
            raise FastMatrixError("'all' cannot be combined with other matrix selections")
        return tuple(jobs)
    selected: dict[str, FastMatrixJob] = {}
    known_ids = {job.run_id: job for job in jobs}
    for token in tokens:
        normalized = token.upper()
        if normalized in VARIANTS:
            matches = [job for job in jobs if job.variant == normalized]
        elif ":" in token:
            variant_text, tau_text = token.split(":", maxsplit=1)
            try:
                key = (variant_text.upper(), int(tau_text))
            except ValueError as exc:
                raise FastMatrixError(f"invalid FAST matrix selection {token!r}") from exc
            matches = [job for job in jobs if (job.variant, job.tau) == key]
        elif token in known_ids:
            matches = [known_ids[token]]
        else:
            raise FastMatrixError(f"unknown FAST matrix selection: {token!r}")
        for job in matches:
            selected[job.run_id] = job
    return tuple(job for job in jobs if job.run_id in selected)


def fast_matrix_job_config(job: FastMatrixJob, base_config: Mapping[str, Any]) -> dict[str, Any]:
    """Return a profile-compatible FAST config for one enumerated matrix job."""
    if job.variant not in VARIANTS or VARIANTS[job.variant] != job.fusion_strategy:
        raise FastMatrixError("FAST job variant and fusion strategy disagree")
    result = dict(base_config)
    result.update(
        fusion_strategy=job.fusion_strategy,
        tau=job.tau,
        local_context=job.local_context,
        boundary=job.boundary,
        learning_rate=job.learning_rate,
        momentum=job.momentum,
        weight_decay=job.weight_decay,
        gradient_clip_norm=job.gradient_clip_norm,
        physical_batch_frames=job.physical_batch_frames,
        target_epochs=1,
        epochs_this_session=1,
    )
    return result


def _positive_float(config: Mapping[str, Any], key: str, default: float) -> float:
    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise FastMatrixError(f"fast.{key} must be positive")
    return float(value)


def _nonnegative_float(config: Mapping[str, Any], key: str, default: float) -> float:
    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        raise FastMatrixError(f"fast.{key} must be non-negative")
    return float(value)


def _positive_int(config: Mapping[str, Any], key: str, default: int) -> int:
    value = config.get(key, default)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise FastMatrixError(f"fast.{key} must be a positive integer")
    return int(value)
