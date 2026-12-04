"""Embedded Baum–Welch, mixture growth, initialization, and checkpoint I/O."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import threading
import time
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np

from lab3.chinese.hmm.gmm import DiagonalGMM, HMMInferenceError, forward_backward
from lab3.chinese.hmm.graph import HMMGraph, transition_parameters_from_graph


class EMError(ValueError):
    """Raised when EM inputs, checkpoints, or occupancy contracts are invalid."""


@dataclass(frozen=True, slots=True)
class TrainingSequence:
    features: np.ndarray
    graph: HMMGraph

    def __post_init__(self) -> None:
        values = np.asarray(self.features, dtype=np.float64)
        if values.ndim != 2 or values.shape[0] == 0 or not np.isfinite(values).all():
            raise EMError("Training sequence features must be finite non-empty [T,D]")
        object.__setattr__(self, "features", values)


@dataclass(frozen=True, slots=True)
class BaumWelchResult:
    model: DiagonalGMM
    iteration: int
    log_likelihoods: tuple[float, ...]
    state_occupancy: np.ndarray
    component_occupancy: np.ndarray
    unsupported_state_ids: tuple[int, ...]
    frame_count: int
    transition_parameters: np.ndarray
    workers_used: int = 1


@dataclass(frozen=True, slots=True)
class EMCheckpoint:
    model: DiagonalGMM
    iteration: int
    log_likelihoods: tuple[float, ...]
    data_hash: str
    config_hash: str
    transition_parameters: np.ndarray | None = None


@dataclass(frozen=True, slots=True)
class GMMInitialization:
    model: DiagonalGMM
    seed_occupancy: np.ndarray
    unsupported_state_ids: tuple[int, ...]
    sequence_frame_labels: tuple[np.ndarray, ...]


@dataclass(slots=True)
class _EMStatistics:
    occupancy: np.ndarray
    first: np.ndarray
    second: np.ndarray
    transition_parameters: np.ndarray
    transition_counts: np.ndarray
    transition_allowed: np.ndarray
    total_log_likelihood: float = 0.0
    frame_count: int = 0
    seen_sequences: int = 0


def _new_em_statistics(
    model: DiagonalGMM,
    initial_transition_parameters: np.ndarray | None,
) -> _EMStatistics:
    transition_rows = model.num_states
    if initial_transition_parameters is not None:
        transition_rows = max(transition_rows, len(initial_transition_parameters))
    if initial_transition_parameters is None:
        transition_parameters = np.zeros((transition_rows, 3), dtype=np.float64)
    else:
        transition_parameters = _pad_transition_parameters(
            np.asarray(initial_transition_parameters, dtype=np.float64).copy(), transition_rows
        )
    return _EMStatistics(
        occupancy=np.zeros_like(model.weights, dtype=np.float64),
        first=np.zeros_like(model.means, dtype=np.float64),
        second=np.zeros_like(model.means, dtype=np.float64),
        transition_parameters=transition_parameters,
        transition_counts=np.zeros_like(transition_parameters),
        transition_allowed=np.zeros_like(transition_parameters, dtype=bool),
    )


def _ensure_transition_capacity(statistics: _EMStatistics, rows: int) -> None:
    if rows <= len(statistics.transition_parameters):
        return
    statistics.transition_parameters = _pad_transition_parameters(
        statistics.transition_parameters, rows
    )
    statistics.transition_counts = np.pad(
        statistics.transition_counts, ((0, rows - len(statistics.transition_counts)), (0, 0))
    )
    statistics.transition_allowed = np.pad(
        statistics.transition_allowed, ((0, rows - len(statistics.transition_allowed)), (0, 0))
    )


def _accumulate_sequence(
    current: DiagonalGMM,
    base_num_states: int,
    sequence: TrainingSequence,
    statistics: _EMStatistics,
) -> None:
    values = sequence.features
    if values.shape[1] != current.dimension:
        raise EMError("Feature dimension does not match GMM model")
    transition_ids = sequence.graph.transition_state_ids
    transition_state_count = max(
        base_num_states,
        int(transition_ids.max()) + 1 if len(transition_ids) else 0,
    )
    _ensure_transition_capacity(statistics, transition_state_count)
    transition_ids = sequence.graph.transition_state_ids
    initial_parameters = transition_parameters_from_graph(
        sequence.graph, num_states=len(statistics.transition_parameters)
    )
    missing_parameters = statistics.transition_parameters.sum(axis=1) == 0
    referenced = np.unique(transition_ids)
    initialize_ids = referenced[missing_parameters[referenced]]
    statistics.transition_parameters[initialize_ids] = initial_parameters[initialize_ids]
    graph = sequence.graph.with_transition_parameters(statistics.transition_parameters)
    graph_ids = graph.emission_state_ids
    if np.any(graph_ids >= current.num_states):
        raise EMError("Graph references an emission state outside the GMM")
    log_emissions = current.log_prob(values, state_ids=graph_ids)
    try:
        posterior = forward_backward(
            log_emissions,
            graph.transition_log_probs,
            graph.initial_log_probs,
            graph.final_log_probs,
        )
    except HMMInferenceError as exc:
        raise EMError(f"Baum–Welch failed for a sequence: {exc}") from exc

    statistics.total_log_likelihood += posterior.log_likelihood
    statistics.frame_count += len(values)
    statistics.seen_sequences += 1
    local_transition_counts = np.zeros((len(graph.states), 3), dtype=np.float64)
    for arc_type in range(3):
        local_transition_counts[:, arc_type] = (
            posterior.transition_counts * (graph.transition_arc_types == arc_type)
        ).sum(axis=1)
        local_transition_counts[:, arc_type] += (
            posterior.final_counts * (graph.final_arc_types == arc_type)
        )
        statistics.transition_allowed[transition_ids, arc_type] |= (
            np.any(graph.transition_arc_types == arc_type, axis=1)
            | (graph.final_arc_types == arc_type)
        )
    np.add.at(statistics.transition_counts, transition_ids, local_transition_counts)
    for state_id in np.unique(graph_ids):
        node_columns = np.flatnonzero(graph_ids == state_id)
        state_gamma = posterior.posterior[:, node_columns].sum(axis=1)
        state_component_log = current.component_log_prob(
            values, state_ids=[int(state_id)]
        )[:, 0, :]
        log_weights = np.full(current.num_mixtures, -np.inf, dtype=np.float64)
        positive = current.weights[state_id] > 0
        np.log(current.weights[state_id], out=log_weights, where=positive)
        component_scores = state_component_log + log_weights[None, :]
        normalizers = np.logaddexp.reduce(component_scores, axis=1)
        responsibilities = np.exp(component_scores - normalizers[:, None]) * state_gamma[:, None]
        statistics.occupancy[state_id] += responsibilities.sum(axis=0)
        statistics.first[state_id] += responsibilities.T @ values
        statistics.second[state_id] += responsibilities.T @ np.square(values)


def _run_parallel_em_pass(
    current: DiagonalGMM,
    sequences: Any,
    *,
    base_num_states: int,
    initial_transition_parameters: np.ndarray | None,
    num_workers: int,
    progress_callback: Callable[[Mapping[str, Any]], None] | None,
    iteration: int,
    mixtures: int,
) -> tuple[_EMStatistics, int]:
    sample_ids = tuple(sequences.sample_ids)
    if not sample_ids:
        return _new_em_statistics(current, initial_transition_parameters), 1
    workers = min(num_workers, len(sample_ids))
    shard_size = math.ceil(len(sample_ids) / workers)
    shards = [sample_ids[start:start + shard_size] for start in range(0, len(sample_ids), shard_size)]
    completed = [0]
    completed_lock = threading.Lock()

    def report(phase: str) -> None:
        if progress_callback is None:
            return
        with completed_lock:
            count = completed[0]
        progress_callback({
            "phase": "em",
            "event": phase,
            "iteration": iteration,
            "samples_completed": count,
            "samples_total": len(sample_ids),
            "mixtures": mixtures,
            "workers": workers,
        })

    def process_shard(shard: Sequence[str]) -> _EMStatistics:
        statistics = _new_em_statistics(current, initial_transition_parameters)
        pending_progress = 0
        for sample_id in shard:
            sequence = sequences.load_sample(sample_id)
            if sequence is not None:
                _accumulate_sequence(current, base_num_states, sequence, statistics)
            pending_progress += 1
            if pending_progress >= 128:
                with completed_lock:
                    completed[0] += pending_progress
                pending_progress = 0
        if pending_progress:
            with completed_lock:
                completed[0] += pending_progress
        return statistics

    report("start")
    results: list[_EMStatistics | None] = [None] * len(shards)
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        blas_limits = nullcontext()
    else:
        # Four Python workers should not each start a second multi-core BLAS pool.
        blas_limits = threadpool_limits(limits=1)
    with blas_limits:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="hmm-em") as executor:
            futures = {executor.submit(process_shard, shard): index for index, shard in enumerate(shards)}
            pending = set(futures)
            last_report = time.monotonic()
            while pending:
                done, pending = wait(pending, timeout=1.0, return_when=FIRST_COMPLETED)
                for future in done:
                    results[futures[future]] = future.result()
                now = time.monotonic()
                if done or now - last_report >= 1.0:
                    report("update")
                    last_report = now

    merged = _new_em_statistics(current, initial_transition_parameters)
    for worker_statistics in results:
        if worker_statistics is None:
            raise EMError("An EM worker did not return sufficient statistics")
        _ensure_transition_capacity(merged, len(worker_statistics.transition_parameters))
        merged.occupancy += worker_statistics.occupancy
        merged.first += worker_statistics.first
        merged.second += worker_statistics.second
        _ensure_transition_capacity(merged, len(worker_statistics.transition_counts))
        merged.transition_counts += worker_statistics.transition_counts
        merged.transition_allowed |= worker_statistics.transition_allowed
        worker_has_parameters = worker_statistics.transition_parameters.sum(axis=1) > 0
        merged_missing = merged.transition_parameters.sum(axis=1) == 0
        initialize_ids = np.flatnonzero(worker_has_parameters & merged_missing)
        merged.transition_parameters[initialize_ids] = worker_statistics.transition_parameters[initialize_ids]
        merged.total_log_likelihood += worker_statistics.total_log_likelihood
        merged.frame_count += worker_statistics.frame_count
        merged.seen_sequences += worker_statistics.seen_sequences
    report("complete")
    return merged, workers


def initialize_diagonal_gmm(
    sequences: Iterable[TrainingSequence] | Callable[[], Iterable[TrainingSequence]],
    *,
    num_states: int,
    num_mixtures: int = 1,
    variance_floor: float = 0.001,
    keep_sequence_frame_labels: bool = False,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> GMMInitialization:
    """Initialize states by uniform segmentation of each graph's direct path.

    Unsupported states receive pooled finite parameters only as placeholders and
    remain listed in ``unsupported_state_ids``; the full-run export gate must
    reject them until real frames provide occupancy.
    """
    if num_states <= 0 or num_mixtures <= 0 or variance_floor <= 0:
        raise EMError("num_states, num_mixtures and variance_floor must be positive")
    count = np.zeros(num_states, dtype=np.float64)
    first = None
    second = None
    total_count = 0
    pooled_sum = None
    pooled_square = None
    all_labels: list[np.ndarray] = []
    total_samples = len(sequences.sample_ids) if hasattr(sequences, "sample_ids") else None
    if progress_callback is not None:
        progress_callback({
            "phase": "initialize", "event": "start",
            "samples_completed": 0, "samples_total": total_samples,
            "workers": 1,
        })
    started = time.monotonic()
    last_report = started
    processed = 0
    for sequence in _sequence_iter(sequences):
        values = sequence.features
        if first is None:
            first = np.zeros((num_states, values.shape[1]), dtype=np.float64)
            second = np.zeros_like(first)
            pooled_sum = np.zeros(values.shape[1], dtype=np.float64)
            pooled_square = np.zeros(values.shape[1], dtype=np.float64)
        if values.shape[1] != first.shape[1]:
            raise EMError("All initialization sequences must share feature dimension")
        path = _direct_path(sequence.graph)
        if values.shape[0] < len(path):
            raise EMError(
                f"Sequence has {values.shape[0]} frames but direct transcript path requires {len(path)} states"
            )
        frame_labels = np.floor(np.arange(values.shape[0]) * len(path) / values.shape[0]).astype(np.int64)
        graph_state_ids = sequence.graph.emission_state_ids[np.asarray(path, dtype=np.int64)]
        labels = graph_state_ids[frame_labels]
        if np.any(labels >= num_states):
            raise EMError("Transcript graph emission ID exceeds configured M0 state count")
        for state_id in np.unique(labels):
            selected = values[labels == state_id]
            count[state_id] += len(selected)
            first[state_id] += selected.sum(axis=0)
            second[state_id] += np.square(selected).sum(axis=0)
        pooled_sum += values.sum(axis=0)
        pooled_square += np.square(values).sum(axis=0)
        total_count += len(values)
        processed += 1
        if keep_sequence_frame_labels:
            all_labels.append(labels)
        now = time.monotonic()
        if progress_callback is not None and now - last_report >= 1.0:
            progress_callback({
                "phase": "initialize", "event": "update",
                "samples_completed": processed, "samples_total": total_samples,
                "workers": 1,
            })
            last_report = now
    if total_count == 0 or first is None or second is None or pooled_sum is None or pooled_square is None:
        raise EMError("At least one training sequence is required for GMM initialization")
    if progress_callback is not None:
        progress_callback({
            "phase": "initialize", "event": "complete",
            "samples_completed": total_samples if total_samples is not None else processed,
            "samples_total": total_samples if total_samples is not None else processed,
            "workers": 1,
        })
    pooled_mean = pooled_sum / total_count
    pooled_variance = np.maximum(pooled_square / total_count - np.square(pooled_mean), variance_floor)
    means = np.broadcast_to(pooled_mean, (num_states, num_mixtures, len(pooled_mean))).copy()
    variances = np.broadcast_to(pooled_variance, means.shape).copy()
    weights = np.zeros((num_states, num_mixtures), dtype=np.float64)
    weights[:, 0] = 1.0
    supported = count > 0
    means[supported, 0] = first[supported] / count[supported, None]
    variances[supported, 0] = np.maximum(
        second[supported] / count[supported, None] - np.square(means[supported, 0]),
        variance_floor,
    )
    return GMMInitialization(
        DiagonalGMM(weights, means, variances), count,
        tuple(np.flatnonzero(~supported).astype(int).tolist()), tuple(all_labels),
    )


def embedded_baum_welch(
    model: DiagonalGMM,
    sequences: Sequence[TrainingSequence] | Callable[[], Iterable[TrainingSequence]],
    *,
    max_iterations: int,
    variance_floor: float = 0.001,
    min_component_occupancy: float = 3.0,
    target_mixtures: int | None = None,
    split_occupancy: float = 6.0,
    split_child_occupancy: float = 3.0,
    initial_transition_parameters: np.ndarray | None = None,
    prior_log_likelihoods: Sequence[float] = (),
    num_workers: int = 1,
    progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
) -> BaumWelchResult:
    """Run transcript-constrained Baum–Welch while accumulating diagonal stats.

    ``sequences`` can be a factory so large datasets are streamed again for
    each EM iteration. The exact graph topology is fixed; self, advance, and
    exit probabilities are re-estimated per original emitting state alongside
    diagonal Gaussian emissions.
    """
    if max_iterations <= 0 or variance_floor <= 0 or min_component_occupancy < 0:
        raise EMError("EM iteration, variance floor, and occupancy settings are invalid")
    if target_mixtures is not None and target_mixtures <= 0:
        raise EMError("target_mixtures must be positive")
    current = model
    history = [float(value) for value in prior_log_likelihoods]
    latest_state_occupancy = np.zeros(model.num_states, dtype=np.float64)
    latest_component_occupancy = np.zeros_like(model.weights)
    total_frames = 0
    transition_parameters = (
        None if initial_transition_parameters is None
        else np.asarray(initial_transition_parameters, dtype=np.float64).copy()
    )
    if transition_parameters is not None:
        row_sums = transition_parameters.sum(axis=1) if transition_parameters.ndim == 2 else np.asarray([])
        if (
            transition_parameters.ndim != 2 or transition_parameters.shape[1] != 3
            or not np.isfinite(transition_parameters).all() or np.any(transition_parameters < 0)
            or not np.all(np.isclose(row_sums, 0.0, atol=1e-8) | np.isclose(row_sums, 1.0, atol=1e-8))
        ):
            raise EMError("initial transition parameters must be [states,3] probability rows")
    transition_smoothing = 1e-8
    workers_used = 1

    for _ in range(max_iterations):
        iteration = len(history) + 1
        parallel_source = (
            int(num_workers) > 1
            and callable(getattr(sequences, "load_sample", None))
            and bool(getattr(sequences, "parallel_safe", False))
            and hasattr(sequences, "sample_ids")
        )
        if parallel_source:
            statistics, workers_used = _run_parallel_em_pass(
                current,
                sequences,
                base_num_states=model.num_states,
                initial_transition_parameters=transition_parameters,
                num_workers=max(1, int(num_workers)),
                progress_callback=progress_callback,
                iteration=iteration,
                mixtures=current.num_mixtures,
            )
        else:
            statistics = _new_em_statistics(current, transition_parameters)
            total_samples = (
                len(sequences.sample_ids)
                if hasattr(sequences, "sample_ids")
                else (len(sequences) if isinstance(sequences, Sequence) else None)
            )
            if progress_callback is not None:
                progress_callback({
                    "phase": "em", "event": "start", "iteration": iteration,
                    "samples_completed": 0, "samples_total": total_samples,
                    "mixtures": current.num_mixtures, "workers": 1,
                })
            started = time.monotonic()
            processed = 0
            last_report = started
            for sequence in _sequence_iter(sequences):
                _accumulate_sequence(current, model.num_states, sequence, statistics)
                processed += 1
                now = time.monotonic()
                if progress_callback is not None and now - last_report >= 1.0:
                    progress_callback({
                        "phase": "em", "event": "update", "iteration": iteration,
                        "samples_completed": processed, "samples_total": total_samples,
                        "mixtures": current.num_mixtures, "workers": 1,
                    })
                    last_report = now
            if progress_callback is not None:
                progress_callback({
                    "phase": "em", "event": "complete", "iteration": iteration,
                    "samples_completed": processed,
                    "samples_total": total_samples if total_samples is not None else processed,
                    "mixtures": current.num_mixtures, "workers": 1,
                })

        if statistics.seen_sequences == 0 or statistics.frame_count == 0:
            raise EMError("Baum–Welch received no training sequences")

        current = _maximize(
            current, statistics.occupancy, statistics.first, statistics.second,
            variance_floor=variance_floor,
            min_component_occupancy=min_component_occupancy,
        )
        transition_parameters = _maximize_transition_parameters(
            statistics.transition_parameters,
            statistics.transition_counts,
            statistics.transition_allowed,
            smoothing=transition_smoothing,
        )
        if target_mixtures is not None:
            current, _ = grow_mixtures(
                current, statistics.occupancy, target_mixtures=target_mixtures,
                min_component_occupancy=split_occupancy,
                min_child_occupancy=split_child_occupancy,
            )
            statistics.occupancy = _pad_component_counts(statistics.occupancy, current.num_mixtures)
        history.append(statistics.total_log_likelihood / statistics.frame_count)
        latest_state_occupancy = statistics.occupancy.sum(axis=1)
        latest_component_occupancy = statistics.occupancy
        total_frames = statistics.frame_count

    return BaumWelchResult(
        current, len(history), tuple(history), latest_state_occupancy,
        latest_component_occupancy,
        tuple(np.flatnonzero(latest_state_occupancy <= 0).astype(int).tolist()),
        total_frames,
        transition_parameters if transition_parameters is not None else np.zeros((0, 3), dtype=np.float64),
        workers_used,
    )


def grow_mixtures(
    model: DiagonalGMM,
    component_occupancy: np.ndarray,
    *,
    target_mixtures: int,
    min_component_occupancy: float = 6.0,
    min_child_occupancy: float = 3.0,
    split_offset: float = 0.2,
) -> tuple[DiagonalGMM, np.ndarray]:
    """Split highest-occupancy eligible components along their largest variance."""
    occupancy = np.asarray(component_occupancy, dtype=np.float64)
    if occupancy.shape != model.weights.shape or not np.isfinite(occupancy).all() or np.any(occupancy < 0):
        raise EMError("component_occupancy must match GMM weights and be finite/non-negative")
    if target_mixtures <= 0:
        raise EMError("target_mixtures must be positive")
    if min_component_occupancy < 2 * min_child_occupancy or min_child_occupancy <= 0 or split_offset <= 0:
        raise EMError("Mixture split occupancy/offset settings are invalid")

    states, _, dimension = model.means.shape
    mixture_capacity = max(model.num_mixtures, target_mixtures)
    weights = np.zeros((states, mixture_capacity), dtype=np.float64)
    means = np.zeros((states, mixture_capacity, dimension), dtype=np.float64)
    variances = np.ones((states, mixture_capacity, dimension), dtype=np.float64)
    split_counts = np.zeros((states, mixture_capacity), dtype=np.float64)
    active_counts = np.zeros(states, dtype=np.int64)
    for state_id in range(states):
        active_indices = np.flatnonzero(model.weights[state_id] > 0)
        active_count = len(active_indices)
        if active_count == 0:
            raise EMError(f"GMM state {state_id} has no active mixture")
        weights[state_id, :active_count] = model.weights[state_id, active_indices]
        means[state_id, :active_count] = model.means[state_id, active_indices]
        variances[state_id, :active_count] = model.variances[state_id, active_indices]
        split_counts[state_id, :active_count] = occupancy[state_id, active_indices]

        while active_count < target_mixtures:
            eligible = [
                index for index in range(active_count)
                if split_counts[state_id, index] >= min_component_occupancy
                and split_counts[state_id, index] / 2.0 >= min_child_occupancy
            ]
            if not eligible:
                break
            source_index = max(eligible, key=lambda index: (split_counts[state_id, index], -index))
            variance_axis = int(np.argmax(variances[state_id, source_index]))
            offset = split_offset * math.sqrt(float(variances[state_id, source_index, variance_axis]))
            child_mean = means[state_id, source_index].copy()
            child_mean[variance_axis] += offset
            means[state_id, source_index, variance_axis] -= offset
            child_index = active_count
            means[state_id, child_index] = child_mean
            variances[state_id, child_index] = variances[state_id, source_index]
            old_weight = weights[state_id, source_index]
            weights[state_id, source_index] = old_weight / 2.0
            weights[state_id, child_index] = old_weight / 2.0
            child_occupancy = split_counts[state_id, source_index] / 2.0
            split_counts[state_id, source_index] = child_occupancy
            split_counts[state_id, child_index] = child_occupancy
            active_count += 1
        weights[state_id, :active_count] /= weights[state_id, :active_count].sum()
        active_counts[state_id] = active_count

    return DiagonalGMM(weights, means, variances), active_counts


def save_em_checkpoint(path: str | Path, checkpoint: EMCheckpoint) -> Path:
    """Atomically save resumable GMM parameters with data/config hashes."""
    if checkpoint.iteration < 0 or not checkpoint.data_hash or not checkpoint.config_hash:
        raise EMError("EM checkpoint requires non-negative iteration and data/config hashes")
    if checkpoint.transition_parameters is not None:
        parameters = np.asarray(checkpoint.transition_parameters, dtype=np.float64)
        row_sums = parameters.sum(axis=1) if parameters.ndim == 2 else np.asarray([])
        if (
            parameters.ndim != 2 or parameters.shape[1] != 3
            or not np.isfinite(parameters).all() or np.any(parameters < 0)
            or not np.all(np.isclose(row_sums, 0.0, atol=1e-8) | np.isclose(row_sums, 1.0, atol=1e-8))
        ):
            raise EMError("Transition checkpoint rows must be [self,advance,exit] probabilities summing to zero or one")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "weights": np.ascontiguousarray(checkpoint.model.weights),
        "means": np.ascontiguousarray(checkpoint.model.means),
        "variances": np.ascontiguousarray(checkpoint.model.variances),
    }
    if checkpoint.transition_parameters is not None:
        arrays["transition_parameters"] = np.ascontiguousarray(checkpoint.transition_parameters)
    metadata = {
        "schema_version": 1,
        "iteration": checkpoint.iteration,
        "log_likelihoods": list(checkpoint.log_likelihoods),
        "data_hash": checkpoint.data_hash,
        "config_hash": checkpoint.config_hash,
        "array_sha256": {key: _array_sha256(value) for key, value in arrays.items()},
        "has_transition_parameters": checkpoint.transition_parameters is not None,
    }
    encoded = np.frombuffer(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8"), dtype=np.uint8)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", prefix=f".{output.name}.", suffix=".tmp", dir=output.parent, delete=False) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, **arrays, metadata=encoded)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return output


def load_em_checkpoint(
    path: str | Path,
    *,
    expected_data_hash: str,
    expected_config_hash: str,
) -> EMCheckpoint:
    """Load an EM checkpoint only when payload and immutable hashes match."""
    try:
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: np.array(archive[key]) for key in ("weights", "means", "variances")}
            metadata = json.loads(archive["metadata"].tobytes().decode("utf-8"))
            if "transition_parameters" in archive.files:
                arrays["transition_parameters"] = np.array(archive["transition_parameters"])
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
        raise EMError(f"Cannot read EM checkpoint {path}: {exc}") from exc
    if not isinstance(metadata, dict) or metadata.get("schema_version") != 1:
        raise EMError("Unsupported or malformed EM checkpoint schema")
    if metadata.get("data_hash") != expected_data_hash:
        raise EMError("EM checkpoint training data hash does not match")
    if metadata.get("config_hash") != expected_config_hash:
        raise EMError("EM checkpoint configuration hash does not match")
    for key, array in arrays.items():
        if metadata.get("array_sha256", {}).get(key) != _array_sha256(array):
            raise EMError(f"EM checkpoint {key} checksum mismatch")
    if "transition_parameters" in arrays:
        parameters = arrays["transition_parameters"]
        row_sums = parameters.sum(axis=1) if parameters.ndim == 2 else np.asarray([])
        if (
            parameters.ndim != 2 or parameters.shape[1] != 3
            or not np.isfinite(parameters).all() or np.any(parameters < 0)
            or not np.all(np.isclose(row_sums, 0.0, atol=1e-8) | np.isclose(row_sums, 1.0, atol=1e-8))
        ):
            raise EMError("Malformed transition parameters in EM checkpoint")
    try:
        model = DiagonalGMM(arrays["weights"], arrays["means"], arrays["variances"])
        return EMCheckpoint(
            model, int(metadata["iteration"]), tuple(float(value) for value in metadata["log_likelihoods"]),
            expected_data_hash, expected_config_hash, arrays.get("transition_parameters"),
        )
    except (KeyError, TypeError, ValueError, HMMInferenceError) as exc:
        raise EMError(f"Malformed EM checkpoint parameters: {exc}") from exc


def _maximize(
    model: DiagonalGMM,
    occupancy: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    *,
    variance_floor: float,
    min_component_occupancy: float,
) -> DiagonalGMM:
    weights = np.zeros_like(model.weights)
    means = model.means.copy()
    variances = model.variances.copy()
    for state_id in range(model.num_states):
        active = np.flatnonzero(model.weights[state_id] > 0)
        if len(active) == 0:
            raise EMError(f"GMM state {state_id} has no active mixture")
        counts = occupancy[state_id, active]
        positive = counts > 0
        if not np.any(positive):
            weights[state_id, active] = model.weights[state_id, active]
            continue
        adjusted_counts = counts + 1e-8
        weights[state_id, active] = adjusted_counts / adjusted_counts.sum()
        for local_index, mixture_index in enumerate(active):
            count = counts[local_index]
            if count < min_component_occupancy:
                continue
            mean = first[state_id, mixture_index] / count
            variance = second[state_id, mixture_index] / count - np.square(mean)
            means[state_id, mixture_index] = mean
            variances[state_id, mixture_index] = np.maximum(variance, variance_floor)
    return DiagonalGMM(weights, means, variances)


def _maximize_transition_parameters(
    previous: np.ndarray,
    counts: np.ndarray,
    allowed: np.ndarray,
    *,
    smoothing: float,
) -> np.ndarray:
    if previous.shape != counts.shape or previous.shape != allowed.shape or previous.ndim != 2 or previous.shape[1] != 3:
        raise EMError("Transition statistics must have compatible [states,3] shapes")
    if smoothing <= 0 or not np.isfinite(smoothing):
        raise EMError("transition smoothing must be finite and positive")
    updated = previous.copy()
    for state_id in range(len(updated)):
        categories = np.flatnonzero(allowed[state_id])
        if len(categories) == 0:
            continue
        state_counts = counts[state_id, categories]
        if state_counts.sum() <= 0:
            mass = previous[state_id, categories]
            if mass.sum() > 0:
                updated[state_id] = 0.0
                updated[state_id, categories] = mass / mass.sum()
            continue
        smoothed = state_counts + smoothing
        updated[state_id] = 0.0
        updated[state_id, categories] = smoothed / smoothed.sum()
    return updated


def _pad_transition_parameters(parameters: np.ndarray, target_states: int) -> np.ndarray:
    padded = np.zeros((target_states, 3), dtype=np.float64)
    padded[:len(parameters)] = parameters
    return padded


def _sequence_iter(
    sequences: Sequence[TrainingSequence] | Callable[[], Iterable[TrainingSequence]],
) -> Iterable[TrainingSequence]:
    return sequences() if callable(sequences) else sequences


def _direct_path(graph: HMMGraph) -> list[int]:
    starts = np.flatnonzero(np.isfinite(graph.initial_log_probs))
    goals = set(np.flatnonzero(np.isfinite(graph.final_log_probs)).astype(int).tolist())
    if len(starts) != 1 or not goals:
        raise EMError("Uniform initialization currently requires one graph start and at least one final")
    start = int(starts[0])
    queue = deque([start])
    previous: dict[int, int | None] = {start: None}
    goal: int | None = None
    while queue:
        source = queue.popleft()
        if source in goals:
            goal = source
            break
        targets = np.flatnonzero(np.isfinite(graph.transition_log_probs[source]))
        ordered = sorted(
            (int(target) for target in targets if int(target) != source),
            key=lambda target: (graph.states[target].role == "short_gap", target),
        )
        for target in ordered:
            if target not in previous:
                previous[target] = source
                queue.append(target)
    if goal is None:
        raise EMError("Transcript graph has no direct path for uniform initialization")
    path: list[int] = []
    node: int | None = goal
    while node is not None:
        path.append(node)
        node = previous[node]
    path.reverse()
    return path


def _pad_component_counts(occupancy: np.ndarray, target_mixtures: int) -> np.ndarray:
    if occupancy.shape[1] >= target_mixtures:
        return occupancy
    padded = np.zeros((occupancy.shape[0], target_mixtures), dtype=np.float64)
    padded[:, :occupancy.shape[1]] = occupancy
    return padded


def _array_sha256(array: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(str(contiguous.dtype).encode("ascii"))
    digest.update(np.asarray(contiguous.shape, dtype=np.int64).tobytes())
    digest.update(contiguous.tobytes())
    return digest.hexdigest()
