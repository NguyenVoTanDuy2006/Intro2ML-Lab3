"""Exact, chunked Gaussian-likelihood scoring for PHMM state merges."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
import heapq
from dataclasses import dataclass

import numpy as np

from lab3.chinese.hmm.gmm import DiagonalGMM


class StateTyingError(ValueError):
    """Raised for invalid state-tying statistics or scoring settings."""


@dataclass(frozen=True, slots=True)
class MergeCandidate:
    pair: tuple[int, int]
    cost: float


@dataclass(frozen=True, slots=True)
class SplitDecision:
    parent: tuple[int, ...]
    children: tuple[tuple[int, ...], tuple[int, ...]]
    gain: float


@dataclass(frozen=True, slots=True)
class SplitResult:
    leaves: tuple[tuple[int, ...], ...]
    questions: tuple[SplitDecision, ...]


@dataclass(frozen=True, slots=True)
class MergeDecision:
    left: tuple[int, ...]
    right: tuple[int, ...]
    merged: tuple[int, ...]
    cost: float


@dataclass(frozen=True, slots=True)
class MergeResult:
    leaves: tuple[tuple[int, ...], ...]
    merges: tuple[MergeDecision, ...]
    max_heap_entries: int


@dataclass(frozen=True, slots=True)
class PositionTyingResult:
    position: int
    class_to_cluster: np.ndarray
    clusters: tuple[tuple[int, ...], ...]
    split: SplitResult
    merge: MergeResult


def cluster_log_likelihood(
    occupancy: float,
    first_moment: np.ndarray,
    second_moment: np.ndarray,
    *,
    covariance_floor: float,
) -> float:
    """Return the full-covariance Gaussian log-likelihood from moments."""
    if occupancy <= 0 or not np.isfinite(occupancy):
        raise StateTyingError("Cluster occupancy must be finite and positive")
    first = np.asarray(first_moment, dtype=np.float64)
    second = np.asarray(second_moment, dtype=np.float64)
    if first.ndim != 1 or second.shape != (len(first), len(first)):
        raise StateTyingError("Cluster moments have incompatible dimensions")
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        raise StateTyingError("Cluster moments must be finite")
    if covariance_floor <= 0 or not np.isfinite(covariance_floor):
        raise StateTyingError("covariance_floor must be finite and positive")
    mean = first / occupancy
    covariance = second / occupancy - np.outer(mean, mean)
    covariance = (covariance + covariance.T) * 0.5
    eigenvalues = np.linalg.eigvalsh(covariance)
    log_determinant = float(np.log(np.maximum(eigenvalues, covariance_floor)).sum())
    dimension = len(first)
    return -0.5 * occupancy * (
        dimension * (1.0 + np.log(2.0 * np.pi)) + log_determinant
    )


def best_merge_exhaustive(
    statistics: tuple[np.ndarray, np.ndarray, np.ndarray],
    active_ids: np.ndarray,
    *,
    covariance_floor: float,
) -> MergeCandidate:
    """Reference O(N²) search used for tiny differential fixtures."""
    occupancy, first, second, ids = _validate_statistics(statistics, active_ids)
    if len(ids) < 2:
        raise StateTyingError("At least two active clusters are required")
    best: MergeCandidate | None = None
    for left_index, left_id in enumerate(ids[:-1]):
        for right_id in ids[left_index + 1:]:
            candidate = _score_pair(
                int(left_id), int(right_id), occupancy, first, second, covariance_floor
            )
            if best is None or (candidate.cost, candidate.pair) < (best.cost, best.pair):
                best = candidate
    assert best is not None
    return best


def best_merge_chunked(
    statistics: tuple[np.ndarray, np.ndarray, np.ndarray],
    active_ids: np.ndarray,
    *,
    chunk_size: int = 32,
    covariance_floor: float,
) -> MergeCandidate:
    """Find the exact minimum merge cost while bounding candidate memory.

    Blocks hold at most ``chunk_size × chunk_size`` candidates. Scores use the
    same eigenvalue floor and lexicographic tie-break as the exhaustive oracle.
    No approximate neighbor search or diagonal covariance shortcut is used.
    """
    occupancy, first, second, ids = _validate_statistics(statistics, active_ids)
    if len(ids) < 2:
        raise StateTyingError("At least two active clusters are required")
    if chunk_size <= 0:
        raise StateTyingError("chunk_size must be positive")
    if covariance_floor <= 0 or not np.isfinite(covariance_floor):
        raise StateTyingError("covariance_floor must be finite and positive")

    best: MergeCandidate | None = None
    for left_start in range(0, len(ids), chunk_size):
        left_block = ids[left_start:left_start + chunk_size]
        for right_start in range(left_start, len(ids), chunk_size):
            right_block = ids[right_start:right_start + chunk_size]
            left_grid, right_grid = np.meshgrid(left_block, right_block, indexing="ij")
            upper = left_grid < right_grid
            if not np.any(upper):
                continue
            left_ids = left_grid[upper]
            right_ids = right_grid[upper]
            costs = _score_pairs(
                left_ids, right_ids, occupancy, first, second, covariance_floor
            )
            order = np.lexsort((right_ids, left_ids, costs))
            index = int(order[0])
            candidate = MergeCandidate(
                (int(left_ids[index]), int(right_ids[index])), float(costs[index])
            )
            if best is None or (candidate.cost, candidate.pair) < (best.cost, best.pair):
                best = candidate
    assert best is not None
    return best


def _score_pair(
    left_id: int,
    right_id: int,
    occupancy: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    covariance_floor: float,
) -> MergeCandidate:
    return MergeCandidate(
        (left_id, right_id),
        float(_score_pairs(
            np.asarray([left_id]), np.asarray([right_id]), occupancy, first, second,
            covariance_floor,
        )[0]),
    )


def _score_pairs(
    left_ids: np.ndarray,
    right_ids: np.ndarray,
    occupancy: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    covariance_floor: float,
) -> np.ndarray:
    merged_n = occupancy[left_ids] + occupancy[right_ids]
    merged_first = first[left_ids] + first[right_ids]
    merged_second = second[left_ids] + second[right_ids]
    left_likelihood = _cluster_likelihoods(
        occupancy[left_ids], first[left_ids], second[left_ids], covariance_floor
    )
    right_likelihood = _cluster_likelihoods(
        occupancy[right_ids], first[right_ids], second[right_ids], covariance_floor
    )
    merged_likelihood = _cluster_likelihoods(
        merged_n, merged_first, merged_second, covariance_floor
    )
    return left_likelihood + right_likelihood - merged_likelihood


def _cluster_likelihoods(
    occupancy: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    covariance_floor: float,
) -> np.ndarray:
    means = first / occupancy[:, None]
    covariance = second / occupancy[:, None, None] - means[:, :, None] * means[:, None, :]
    covariance = (covariance + np.swapaxes(covariance, -1, -2)) * 0.5
    eigenvalues = np.linalg.eigvalsh(covariance)
    log_determinant = np.log(np.maximum(eigenvalues, covariance_floor)).sum(axis=-1)
    dimension = first.shape[-1]
    return -0.5 * occupancy * (
        dimension * (1.0 + np.log(2.0 * np.pi)) + log_determinant
    )


def _validate_statistics(
    statistics: tuple[np.ndarray, np.ndarray, np.ndarray], active_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if len(statistics) != 3:
        raise StateTyingError("statistics must contain occupancy, first, and second moments")
    occupancy, first, second = (np.asarray(array, dtype=np.float64) for array in statistics)
    ids = np.asarray(active_ids, dtype=np.int64)
    if occupancy.ndim != 1 or first.ndim != 2 or second.ndim != 3:
        raise StateTyingError("Statistics must have shapes [N], [N,D], and [N,D,D]")
    if first.shape[0] != len(occupancy) or second.shape != (len(occupancy), first.shape[1], first.shape[1]):
        raise StateTyingError("Statistics arrays have incompatible dimensions")
    if not np.isfinite(occupancy).all() or not np.isfinite(first).all() or not np.isfinite(second).all():
        raise StateTyingError("Statistics must be finite")
    if np.any(occupancy <= 0):
        raise StateTyingError("All statistics rows must have positive occupancy")
    if ids.ndim != 1 or len(np.unique(ids)) != len(ids) or np.any(ids < 0) or np.any(ids >= len(occupancy)):
        raise StateTyingError("active_ids must be unique in-range indices")
    ids = np.sort(ids)
    return occupancy, first, second, ids


def grow_leaves_to_budget(
    statistics: tuple[np.ndarray, np.ndarray, np.ndarray],
    active_ids: np.ndarray,
    *,
    target_leaves: int,
    seed: int = 42,
    restarts: int = 10,
    max_iter: int = 300,
    covariance_floor: float,
) -> SplitResult:
    """Build data-driven binary questions and expand highest-gain leaves.

    Each candidate question is generated by weighted K=2 Lloyd clustering on
    lexical means, with occupancy as sample weight. The split queue ranks the
    candidates by the full-covariance likelihood gain. Identical means use a
    deterministic lexical-ID midpoint when all seeded restarts are degenerate.
    """
    occupancy, first, second, initial_ids = _validate_statistics(statistics, active_ids)
    if target_leaves <= 0 or target_leaves > len(initial_ids):
        raise StateTyingError("target_leaves must be between one and the active class count")
    if restarts <= 0 or max_iter <= 0:
        raise StateTyingError("restarts and max_iter must be positive")
    if covariance_floor <= 0 or not np.isfinite(covariance_floor):
        raise StateTyingError("covariance_floor must be finite and positive")
    if target_leaves == len(initial_ids):
        return SplitResult(tuple((int(state_id),) for state_id in initial_ids), ())
    if len(initial_ids) < 2:
        raise StateTyingError("At least two lexical classes are needed to split")

    leaf_stats = (occupancy, first, second)
    initial_leaf = tuple(int(state_id) for state_id in initial_ids)
    active: dict[int, tuple[int, ...]] = {0: initial_leaf}
    questions: list[SplitDecision] = []
    queue: list[tuple[float, int, tuple[int, ...], int, tuple[tuple[int, ...], tuple[int, ...]], float]] = []
    next_leaf_id = 1

    def enqueue(leaf_id: int, members: tuple[int, ...]) -> None:
        candidate = _best_question(
            members, leaf_stats, seed=seed, restarts=restarts,
            max_iter=max_iter, covariance_floor=covariance_floor,
        )
        if candidate is None or candidate.gain <= 0:
            return
        heapq.heappush(
            queue,
            (-candidate.gain, min(members), members, leaf_id, candidate.children, candidate.gain),
        )

    enqueue(0, initial_leaf)
    while len(active) < target_leaves and queue:
        _, _, parent, leaf_id, children, gain = heapq.heappop(queue)
        if active.get(leaf_id) != parent:
            continue
        del active[leaf_id]
        questions.append(SplitDecision(parent, children, gain))
        for child in children:
            child_id = next_leaf_id
            next_leaf_id += 1
            active[child_id] = child
            enqueue(child_id, child)

    leaves = tuple(sorted(active.values(), key=lambda item: (min(item), item)))
    return SplitResult(leaves, tuple(questions))


def _best_question(
    members: tuple[int, ...],
    statistics: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    seed: int,
    restarts: int,
    max_iter: int,
    covariance_floor: float,
) -> SplitDecision | None:
    if len(members) < 2:
        return None
    occupancy, first, second = statistics
    ids = np.asarray(members, dtype=np.int64)
    means = first[ids] / occupancy[ids, None]
    best: SplitDecision | None = None
    for restart in range(restarts):
        labels = _weighted_kmeans2(
            means, occupancy[ids], seed=seed, restart=restart,
            max_iter=max_iter, id_salt=(members[0], members[-1]),
        )
        if labels is None or labels.all() or not labels.any():
            continue
        candidate = _score_split(
            members, ids[labels].tolist(), ids[~labels].tolist(), occupancy, first, second,
            covariance_floor,
        )
        if best is None or (candidate.gain, tuple(-v for v in candidate.children[0])) > (
            best.gain, tuple(-v for v in best.children[0])
        ):
            best = candidate
    if best is None:
        midpoint = len(members) // 2
        if midpoint <= 0 or midpoint >= len(members):
            return None
        best = _score_split(
            members, members[:midpoint], members[midpoint:], occupancy, first, second,
            covariance_floor,
        )
    return best if best.gain > 0 else None


def _score_split(
    parent: tuple[int, ...],
    left_ids: list[int],
    right_ids: list[int],
    occupancy: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    covariance_floor: float,
) -> SplitDecision:
    left = tuple(sorted(int(value) for value in left_ids))
    right = tuple(sorted(int(value) for value in right_ids))
    if (min(right), right) < (min(left), left):
        left, right = right, left
    parent_stats = _aggregate_members(parent, occupancy, first, second)
    left_stats = _aggregate_members(left, occupancy, first, second)
    right_stats = _aggregate_members(right, occupancy, first, second)
    gain = (
        cluster_log_likelihood(*left_stats, covariance_floor=covariance_floor)
        + cluster_log_likelihood(*right_stats, covariance_floor=covariance_floor)
        - cluster_log_likelihood(*parent_stats, covariance_floor=covariance_floor)
    )
    return SplitDecision(parent, (left, right), float(gain))


def _weighted_kmeans2(
    values: np.ndarray,
    weights: np.ndarray,
    *,
    seed: int,
    restart: int,
    max_iter: int,
    id_salt: tuple[int, int],
) -> np.ndarray | None:
    """One deterministic occupancy-weighted K=2 k-means++ restart."""
    if len(values) < 2:
        return None
    normalized = weights / weights.sum()
    rng = np.random.default_rng(np.random.SeedSequence([seed, restart, *id_salt]))
    first_index = int(rng.choice(len(values), p=normalized))
    distances = np.square(values - values[first_index]).sum(axis=1)
    probabilities = normalized * distances
    if probabilities.sum() <= 0:
        return None
    second_index = int(rng.choice(len(values), p=probabilities / probabilities.sum()))
    centers = np.stack((values[first_index], values[second_index]))
    labels = np.full(len(values), -1, dtype=np.int8)
    for _ in range(max_iter):
        distances = np.square(values[:, None, :] - centers[None, :, :]).sum(axis=-1)
        updated_labels = np.argmin(distances, axis=1).astype(np.int8)
        if updated_labels.all() or not updated_labels.any():
            return None
        updated_centers = np.stack([
            np.average(values[updated_labels == cluster], axis=0, weights=weights[updated_labels == cluster])
            for cluster in (0, 1)
        ])
        converged = np.array_equal(updated_labels, labels) or np.allclose(
            updated_centers, centers, rtol=0.0, atol=1e-12
        )
        labels, centers = updated_labels, updated_centers
        if converged:
            break
    return labels.astype(bool)


def merge_leaves_to_budget(
    statistics: tuple[np.ndarray, np.ndarray, np.ndarray],
    leaves: list[tuple[int, ...]] | tuple[tuple[int, ...], ...],
    *,
    target_leaves: int,
    block_size: int = 32,
    covariance_floor: float,
) -> MergeResult:
    """Exact bottom-up merging using block minima and a lazy-invalidated heap.

    The heap stores one candidate per block pair rather than one Python object
    per cluster pair. Only block pairs touching removed/new clusters are
    rescored; stale heap entries are discarded by generation number.
    """
    occupancy, first, second, _ = _validate_statistics(
        statistics, np.arange(len(statistics[0]), dtype=np.int64)
    )
    initial_leaves = tuple(tuple(sorted(set(int(v) for v in leaf))) for leaf in leaves)
    if not initial_leaves or any(not leaf for leaf in initial_leaves):
        raise StateTyingError("leaves must be non-empty clusters")
    flattened = [item for leaf in initial_leaves for item in leaf]
    if len(flattened) != len(set(flattened)) or any(item < 0 or item >= len(occupancy) for item in flattened):
        raise StateTyingError("leaves must be a disjoint partition of in-range IDs")
    if target_leaves <= 0 or target_leaves > len(initial_leaves):
        raise StateTyingError("target_leaves must be between one and the initial leaf count")
    if block_size <= 0 or covariance_floor <= 0 or not np.isfinite(covariance_floor):
        raise StateTyingError("block_size and covariance_floor must be positive")
    if target_leaves == len(initial_leaves):
        return MergeResult(tuple(sorted(initial_leaves, key=lambda item: (min(item), item))), (), 0)

    merges_needed = len(initial_leaves) - target_leaves
    capacity = len(initial_leaves) + merges_needed
    cluster_occupancy = np.empty(capacity, dtype=np.float64)
    cluster_first = np.empty((capacity, first.shape[1]), dtype=np.float64)
    cluster_second = np.empty((capacity, first.shape[1], first.shape[1]), dtype=np.float64)
    memberships: list[tuple[int, ...] | None] = [None] * capacity
    active = np.zeros(capacity, dtype=bool)
    for cluster_id, members in enumerate(initial_leaves):
        cluster_occupancy[cluster_id], cluster_first[cluster_id], cluster_second[cluster_id] = _aggregate_members(
            members, occupancy, first, second
        )
        memberships[cluster_id] = members
        active[cluster_id] = True

    block_members: dict[int, set[int]] = {}
    for cluster_id in range(len(initial_leaves)):
        block_members.setdefault(cluster_id // block_size, set()).add(cluster_id)
    versions: dict[tuple[int, int], int] = {}
    latest: dict[tuple[int, int], tuple[float, int, int, int]] = {}
    heap: list[tuple[float, int, int, int, int, int]] = []

    def refresh(key: tuple[int, int]) -> None:
        generation = versions.get(key, 0) + 1
        versions[key] = generation
        left_ids = np.asarray(sorted(block_members.get(key[0], ())), dtype=np.int64)
        right_ids = np.asarray(sorted(block_members.get(key[1], ())), dtype=np.int64)
        if key[0] == key[1]:
            if len(left_ids) < 2:
                latest.pop(key, None)
                return
            row, col = np.triu_indices(len(left_ids), k=1)
            pair_left, pair_right = left_ids[row], left_ids[col]
        elif len(left_ids) and len(right_ids):
            pair_left = np.repeat(left_ids, len(right_ids))
            pair_right = np.tile(right_ids, len(left_ids))
        else:
            latest.pop(key, None)
            return
        costs = _score_pairs(
            pair_left, pair_right, cluster_occupancy, cluster_first, cluster_second,
            covariance_floor,
        )
        order = np.lexsort((pair_right, pair_left, costs))
        index = int(order[0])
        left_id, right_id, cost = int(pair_left[index]), int(pair_right[index]), float(costs[index])
        latest[key] = (cost, left_id, right_id, generation)
        heapq.heappush(heap, (cost, left_id, right_id, key[0], key[1], generation))

    initial_blocks = sorted(block_members)
    for block_index, left_block in enumerate(initial_blocks):
        for right_block in initial_blocks[block_index:]:
            refresh((left_block, right_block))
    max_heap_entries = len(heap)
    decisions: list[MergeDecision] = []
    next_cluster_id = len(initial_leaves)

    while len(decisions) < merges_needed:
        candidate: tuple[float, int, int, int, int, int] | None = None
        while heap:
            item = heapq.heappop(heap)
            cost, left_id, right_id, block_left, block_right, generation = item
            current = latest.get((block_left, block_right))
            if (
                current is not None
                and current == (cost, left_id, right_id, generation)
                and active[left_id]
                and active[right_id]
            ):
                candidate = item
                break
        if candidate is None:
            raise StateTyingError("Merge queue exhausted before reaching the target leaf count")
        cost, left_id, right_id, _, _, _ = candidate
        left_members = memberships[left_id]
        right_members = memberships[right_id]
        assert left_members is not None and right_members is not None
        merged_members = tuple(sorted(left_members + right_members))
        new_id = next_cluster_id
        next_cluster_id += 1
        cluster_occupancy[new_id] = cluster_occupancy[left_id] + cluster_occupancy[right_id]
        cluster_first[new_id] = cluster_first[left_id] + cluster_first[right_id]
        cluster_second[new_id] = cluster_second[left_id] + cluster_second[right_id]
        memberships[new_id] = merged_members
        active[left_id] = False
        active[right_id] = False
        active[new_id] = True
        old_left_block, old_right_block = left_id // block_size, right_id // block_size
        block_members[old_left_block].remove(left_id)
        block_members[old_right_block].remove(right_id)
        new_block = new_id // block_size
        block_members.setdefault(new_block, set()).add(new_id)
        decisions.append(MergeDecision(left_members, right_members, merged_members, cost))

        affected_blocks = {old_left_block, old_right_block, new_block}
        max_block = max(block_members)
        affected_keys = {
            (min(block, other), max(block, other))
            for block in affected_blocks
            for other in range(max_block + 1)
        }
        for key in sorted(affected_keys):
            refresh(key)
        if len(heap) > 4 * max(len(latest), 1) + 1024:
            heap = [
                (cost_value, left_value, right_value, key[0], key[1], generation_value)
                for key, (cost_value, left_value, right_value, generation_value) in latest.items()
            ]
            heapq.heapify(heap)
        max_heap_entries = max(max_heap_entries, len(heap))

    result_leaves = tuple(sorted(
        (memberships[index] for index in np.flatnonzero(active) if memberships[index] is not None),
        key=lambda item: (min(item), item),
    ))
    return MergeResult(result_leaves, tuple(decisions), max_heap_entries)


def _aggregate_members(
    members: tuple[int, ...],
    occupancy: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
) -> tuple[float, np.ndarray, np.ndarray]:
    ids = np.asarray(members, dtype=np.int64)
    return (
        float(occupancy[ids].sum()),
        first[ids].sum(axis=0),
        second[ids].sum(axis=0),
    )


def tie_position(
    statistics: tuple[np.ndarray, np.ndarray, np.ndarray],
    *,
    position: int,
    target_leaves: int,
    pre_merge_leaves: int,
    seed: int = 42,
    covariance_floor: float = 1e-3,
    merge_block_size: int = 32,
) -> PositionTyingResult:
    """Build one position tree, split toward its budget, then merge exactly."""
    occupancy, first, second, _ = _validate_statistics(
        statistics, np.arange(len(statistics[0]), dtype=np.int64)
    )
    unsupported = np.flatnonzero(occupancy <= 0)
    if len(unsupported):
        raise StateTyingError(
            f"Position {position} has unsupported lexical classes: {unsupported[:12].tolist()}"
        )
    if target_leaves <= 0 or pre_merge_leaves < target_leaves:
        raise StateTyingError("pre_merge_leaves must be at least target_leaves")
    split = grow_leaves_to_budget(
        statistics, np.arange(len(occupancy)),
        target_leaves=min(pre_merge_leaves, len(occupancy)),
        seed=seed + position, covariance_floor=covariance_floor,
    )
    if len(split.leaves) < target_leaves:
        raise StateTyingError(
            f"Position {position} stopped at {len(split.leaves)} leaves, below target {target_leaves}"
        )
    merge = merge_leaves_to_budget(
        statistics, split.leaves, target_leaves=target_leaves,
        block_size=merge_block_size, covariance_floor=covariance_floor,
    )
    class_to_cluster = np.full(len(occupancy), -1, dtype=np.int64)
    for cluster_id, members in enumerate(merge.leaves):
        class_to_cluster[np.asarray(members, dtype=np.int64)] = cluster_id
    if np.any(class_to_cluster < 0) or len(np.unique(class_to_cluster)) != target_leaves:
        raise StateTyingError(f"Position {position} did not produce a complete compact state map")
    return PositionTyingResult(position, class_to_cluster, merge.leaves, split, merge)


def build_emission_state_map(
    position_results: tuple[PositionTyingResult, ...] | list[PositionTyingResult],
    *,
    num_lexical_classes: int,
    num_positions: int = 5,
    num_garbage_states: int = 20,
) -> np.ndarray:
    """Map untied lexical positions to compact position-major IDs.

    Garbage IDs remain separate and follow all tied lexical emissions.
    """
    if num_lexical_classes <= 0 or num_positions <= 0 or num_garbage_states < 0:
        raise StateTyingError("lexical classes/positions must be positive and garbage count non-negative")
    results = {result.position: result for result in position_results}
    if set(results) != set(range(num_positions)):
        raise StateTyingError("Exactly one tying result is required for each HMM position")
    target_counts = {len(result.clusters) for result in results.values()}
    if len(target_counts) != 1:
        raise StateTyingError("All HMM positions must use the same lexical leaf budget")
    target = target_counts.pop()
    state_map = np.empty(num_lexical_classes * num_positions + num_garbage_states, dtype=np.int64)
    for position in range(num_positions):
        class_map = results[position].class_to_cluster
        if class_map.shape != (num_lexical_classes,):
            raise StateTyingError("Position class map does not match lexical vocabulary size")
        state_map[position::num_positions][:num_lexical_classes] = (
            position * target + class_map
        )
    lexical_tied_states = num_positions * target
    state_map[num_lexical_classes * num_positions:] = (
        lexical_tied_states + np.arange(num_garbage_states, dtype=np.int64)
    )
    if np.any(state_map < 0) or np.any(state_map >= lexical_tied_states + num_garbage_states):
        raise StateTyingError("State map contains an ID outside its compact output range")
    return state_map


def initialize_tied_gmm(
    position_results: tuple[PositionTyingResult, ...] | list[PositionTyingResult],
    position_shards: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]
    | list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    *,
    m0_model: DiagonalGMM,
    num_lexical_classes: int,
    num_positions: int = 5,
    num_garbage_states: int = 20,
    variance_floor: float = 0.001,
) -> DiagonalGMM:
    """Initialize tied lexical states from pooled moments and copy M0 garbage."""
    if len(position_shards) != num_positions or len(position_results) != num_positions:
        raise StateTyingError("One statistics shard and tying result are required per position")
    target_counts = {len(result.clusters) for result in position_results}
    if len(target_counts) != 1:
        raise StateTyingError("All HMM positions must use the same lexical leaf budget")
    target = target_counts.pop()
    if variance_floor <= 0 or not np.isfinite(variance_floor):
        raise StateTyingError("variance_floor must be finite and positive")
    if m0_model.num_states != num_lexical_classes * num_positions + num_garbage_states:
        raise StateTyingError("M0 state count does not match lexical and garbage classes")
    output_states = num_positions * target + num_garbage_states
    dimension = m0_model.dimension
    weights = np.zeros((output_states, m0_model.num_mixtures), dtype=np.float64)
    means = np.zeros((output_states, m0_model.num_mixtures, dimension), dtype=np.float64)
    variances = np.ones_like(means)
    weights[:num_positions * target, 0] = 1.0

    results = {result.position: result for result in position_results}
    for position in range(num_positions):
        occupancy, first, second = (
            np.asarray(array, dtype=np.float64) for array in position_shards[position]
        )
        if occupancy.shape != (num_lexical_classes,) or first.shape != (num_lexical_classes, dimension):
            raise StateTyingError("Position statistics do not match the M0 dimensions")
        if second.shape != (num_lexical_classes, dimension, dimension):
            raise StateTyingError("Full second moment shard must have shape [classes,D,D]")
        class_map = results[position].class_to_cluster
        for cluster_id, members in enumerate(results[position].clusters):
            ids = np.asarray(members, dtype=np.int64)
            count = float(occupancy[ids].sum())
            if count <= 0:
                raise StateTyingError(f"Tied cluster {position}:{cluster_id} has no occupancy")
            total_first = first[ids].sum(axis=0)
            total_second = second[ids].sum(axis=0)
            mean = total_first / count
            variance = np.diag(total_second / count - np.outer(mean, mean))
            output_id = position * target + cluster_id
            means[output_id, 0] = mean
            variances[output_id, 0] = np.maximum(variance, variance_floor)
            if np.any(class_map[ids] != cluster_id):
                raise StateTyingError("Position cluster membership and class map disagree")

    source_garbage = num_lexical_classes * num_positions
    destination_garbage = num_positions * target
    for garbage_id in range(num_garbage_states):
        source = source_garbage + garbage_id
        destination = destination_garbage + garbage_id
        weights[destination] = m0_model.weights[source]
        means[destination] = m0_model.means[source]
        variances[destination] = m0_model.variances[source]
    return DiagonalGMM(weights, means, variances)


def reestimate_tied_gmm(
    model: DiagonalGMM,
    sequences: Sequence["TrainingSequence"] | Callable[[], Iterable["TrainingSequence"]],
    *,
    max_iterations: int,
    target_mixtures: int | None = None,
    variance_floor: float = 0.001,
    min_component_occupancy: float = 3.0,
) -> "BaumWelchResult":
    """Run embedded Baum–Welch on graphs compiled with the fixed tied map."""
    from lab3.chinese.hmm.em import embedded_baum_welch

    return embedded_baum_welch(
        model,
        sequences,
        max_iterations=max_iterations,
        target_mixtures=target_mixtures,
        variance_floor=variance_floor,
        min_component_occupancy=min_component_occupancy,
    )
