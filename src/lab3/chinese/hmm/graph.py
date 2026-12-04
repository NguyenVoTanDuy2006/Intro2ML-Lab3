"""Transcript-constrained left-to-right HMM graphs for CASIA samples."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np

from lab3.chinese.data.manifest import UNKNOWN_REFERENCE


GARBAGE_ROLES = ("line_start", "line_end", "short_gap", "unknown")
STATES_PER_MODEL = 5


class GraphError(ValueError):
    """Raised when a transcript cannot be represented by the configured graph."""


@dataclass(frozen=True, slots=True)
class GraphState:
    emission_id: int
    role: str
    token: str
    token_index: int
    position: int
    transition_state_id: int


@dataclass(frozen=True, slots=True)
class HMMGraph:
    tokens: tuple[str, ...]
    data_level: str
    states: tuple[GraphState, ...]
    initial_log_probs: np.ndarray
    transition_log_probs: np.ndarray
    final_log_probs: np.ndarray
    transition_arc_types: np.ndarray
    final_arc_types: np.ndarray

    @property
    def emission_state_ids(self) -> np.ndarray:
        return np.fromiter((state.emission_id for state in self.states), dtype=np.int64)

    @property
    def transition_state_ids(self) -> np.ndarray:
        return np.fromiter((state.transition_state_id for state in self.states), dtype=np.int64)

    def validate(self, *, atol: float = 1e-10) -> None:
        n_states = len(self.states)
        if n_states == 0:
            raise GraphError("HMM graph cannot be empty")
        if self.initial_log_probs.shape != (n_states,):
            raise GraphError("initial_log_probs shape must match graph state count")
        if self.final_log_probs.shape != (n_states,):
            raise GraphError("final_log_probs shape must match graph state count")
        if self.transition_log_probs.shape != (n_states, n_states):
            raise GraphError("transition_log_probs must be a square graph-state matrix")
        if self.transition_arc_types.shape != (n_states, n_states):
            raise GraphError("transition_arc_types must match the transition matrix")
        if self.final_arc_types.shape != (n_states,):
            raise GraphError("final_arc_types must match graph state count")
        if np.isnan(self.initial_log_probs).any() or np.isnan(self.final_log_probs).any():
            raise GraphError("Graph probabilities cannot contain NaN")
        if np.isnan(self.transition_log_probs).any():
            raise GraphError("Graph transitions cannot contain NaN")
        allowed_transition = np.isfinite(self.transition_log_probs)
        if np.any(self.transition_arc_types[allowed_transition] < 0) or np.any(self.transition_arc_types[allowed_transition] > 2):
            raise GraphError("Every allowed transition must have an arc category in [0,2]")
        if np.any(self.transition_arc_types[~allowed_transition] != -1):
            raise GraphError("Disallowed transitions must use arc category -1")
        if np.any(np.isfinite(self.final_log_probs) & ((self.final_arc_types < 0) | (self.final_arc_types > 2))):
            raise GraphError("Every final arc must have a transition category in [0,2]")
        if not np.isclose(_logsumexp(self.initial_log_probs), 0.0, atol=atol):
            raise GraphError("Initial probabilities must sum to one")

        outgoing = np.exp(self.transition_log_probs).sum(axis=1) + np.exp(self.final_log_probs)
        if not np.allclose(outgoing, np.ones(n_states), atol=atol, rtol=0.0):
            bad = np.flatnonzero(np.abs(outgoing - 1.0) > atol)
            raise GraphError(f"Outgoing plus final probabilities must sum to one; states={bad[:8].tolist()}")

        reachable = _reachable(self.transition_log_probs, starts=np.flatnonzero(np.isfinite(self.initial_log_probs)))
        if len(reachable) != n_states:
            raise GraphError(f"Unreachable graph states: {sorted(set(range(n_states)) - reachable)[:8]}")
        final_nodes = set(np.flatnonzero(np.isfinite(self.final_log_probs)).tolist())
        can_finish = _reverse_reachable(self.transition_log_probs, final_nodes)
        if len(can_finish) != n_states:
            raise GraphError(f"States cannot reach graph final: {sorted(set(range(n_states)) - can_finish)[:8]}")

    def with_transition_parameters(self, parameters: np.ndarray) -> "HMMGraph":
        """Apply source-state probabilities for self, advance, and exit arcs."""
        values = np.asarray(parameters, dtype=np.float64)
        source_ids = self.transition_state_ids
        if values.ndim != 2 or values.shape[1] != 3 or np.any(source_ids >= values.shape[0]):
            raise GraphError("transition parameters must be [original_states, 3]")
        if not np.isfinite(values).all() or np.any(values < 0):
            raise GraphError("transition parameters must be finite and non-negative")
        transition = np.full_like(self.transition_log_probs, -np.inf)
        final = np.full_like(self.final_log_probs, -np.inf)
        for source, source_id in enumerate(source_ids):
            row_mask = np.isfinite(self.transition_log_probs[source])
            arc_categories = self.transition_arc_types[source, row_mask]
            final_category = int(self.final_arc_types[source]) if np.isfinite(self.final_log_probs[source]) else -1
            present = np.unique(np.concatenate((arc_categories, [final_category] if final_category >= 0 else []))).astype(np.int64)
            category_mass = values[source_id, present]
            mass_sum = float(category_mass.sum())
            if mass_sum <= 0:
                raise GraphError(f"Transition state {source_id} has no probability mass on allowed arcs")
            category_mass /= mass_sum
            normalized = {int(category): float(mass) for category, mass in zip(present, category_mass, strict=True)}
            for category in present:
                targets = np.flatnonzero(row_mask & (self.transition_arc_types[source] == category))
                if len(targets):
                    per_arc = normalized[int(category)] / len(targets)
                    transition[source, targets] = np.log(per_arc)
            if final_category >= 0:
                final[source] = np.log(normalized[final_category])
        updated = HMMGraph(
            self.tokens, self.data_level, self.states, self.initial_log_probs.copy(),
            transition, final, self.transition_arc_types.copy(), self.final_arc_types.copy(),
        )
        updated.validate()
        return updated


def build_transcript_graph(
    tokens: str | Sequence[str | None],
    vocabulary: Mapping[str, int],
    *,
    num_lexical_classes: int | None = None,
    data_level: str,
    state_map: Mapping[int, int] | Sequence[int] | np.ndarray | None = None,
    include_short_gaps: bool = True,
) -> HMMGraph:
    """Compile a GNT character or DGRL line transcript into a five-state graph.

    A line graph always has five-state start/end models and a content path. Each
    between-character gap is optional; when entered, its first four states can
    either advance or exit, so the gap consumes one through five frames. Raw
    garbage and decoded OOV references share the unknown emission model while
    the original text remains available in the sample manifest.
    """
    if data_level not in {"character", "line"}:
        raise GraphError("data_level must be 'character' or 'line'")
    token_list = list(tokens) if not isinstance(tokens, str) else list(tokens)
    if not token_list:
        raise GraphError("Transcript graphs require at least one content token")
    if data_level == "character" and len(token_list) != 1:
        raise GraphError("GNT character graphs require exactly one token")
    if any(isinstance(value, bool) or not isinstance(value, int) or value < 0 for value in vocabulary.values()):
        raise GraphError("Vocabulary IDs must be non-negative integers")
    if num_lexical_classes is None:
        num_lexical_classes = max(vocabulary.values(), default=-1) + 1
    if num_lexical_classes <= 0 or any(value >= num_lexical_classes for value in vocabulary.values()):
        raise GraphError("num_lexical_classes must cover all vocabulary IDs")

    content: list[tuple[str, str]] = []
    normalized_tokens: list[str] = []
    for token in token_list:
        if token is None or token == UNKNOWN_REFERENCE or token not in vocabulary:
            content.append(("unknown", "<unknown>"))
            normalized_tokens.append("<unknown>")
        else:
            content.append(("lexical", token))
            normalized_tokens.append(token)

    segments: list[tuple[str, str, int]] = []
    if data_level == "line":
        segments.append(("line_start", "<line_start>", -1))
    for token_index, ((role, token), original) in enumerate(zip(content, normalized_tokens, strict=True)):
        if token_index and data_level == "line" and include_short_gaps:
            segments.append(("short_gap", "<short_gap>", token_index))
        segments.append((role, token, token_index))
    if data_level == "line":
        segments.append(("line_end", "<line_end>", len(token_list)))

    states: list[GraphState] = []
    segment_nodes: list[tuple[int, ...]] = []
    for role, token, token_index in segments:
        node_ids: list[int] = []
        for position in range(STATES_PER_MODEL):
            if role == "lexical":
                emission_id = vocabulary[token] * STATES_PER_MODEL + position
            else:
                role_index = GARBAGE_ROLES.index(role)
                emission_id = num_lexical_classes * STATES_PER_MODEL + role_index * STATES_PER_MODEL + position
            transition_state_id = emission_id
            if state_map is not None:
                try:
                    emission_id = int(state_map[emission_id])
                except (KeyError, IndexError, TypeError) as exc:
                    raise GraphError(f"State map lacks emission ID {emission_id}") from exc
            node_ids.append(len(states))
            states.append(GraphState(emission_id, role, token, token_index, position, transition_state_id))
        segment_nodes.append(tuple(node_ids))

    transition = np.full((len(states), len(states)), -np.inf, dtype=np.float64)
    arc_types = np.full((len(states), len(states)), -1, dtype=np.int8)
    final = np.full(len(states), -np.inf, dtype=np.float64)
    final_types = np.full(len(states), -1, dtype=np.int8)
    log_half = math.log(0.5)

    def set_arc(source: int, target: int, probability: float, arc_type: int) -> None:
        transition[source, target] = math.log(probability)
        arc_types[source, target] = arc_type

    for segment_index, (role, _, _) in enumerate(segments):
        nodes = segment_nodes[segment_index]
        next_nodes = segment_nodes[segment_index + 1] if segment_index + 1 < len(segments) else ()
        next_role = segments[segment_index + 1][0] if next_nodes else None
        bypass_nodes = segment_nodes[segment_index + 2] if segment_index + 2 < len(segments) else ()

        if role == "short_gap":
            for position in range(STATES_PER_MODEL - 1):
                source = nodes[position]
                set_arc(source, nodes[position + 1], 0.5, 1)
                set_arc(source, next_nodes[0], 0.5, 2)
            set_arc(nodes[-1], next_nodes[0], 1.0, 2)
            continue

        for position in range(STATES_PER_MODEL - 1):
            source = nodes[position]
            set_arc(source, source, 0.5, 0)
            set_arc(source, nodes[position + 1], 0.5, 1)

        last = nodes[-1]
        if role == "line_end" or not next_nodes:
            set_arc(last, last, 0.5, 0)
            final[last] = log_half
            final_types[last] = 2
        elif role == "lexical" and next_role == "short_gap":
            if len(bypass_nodes) == 0:
                raise GraphError("Gap branch lacks its following content segment")
            set_arc(last, last, 0.5, 0)
            set_arc(last, next_nodes[0], 0.25, 2)
            set_arc(last, bypass_nodes[0], 0.25, 2)
        else:
            set_arc(last, last, 0.5, 0)
            set_arc(last, next_nodes[0], 0.5, 2)

    initial = np.full(len(states), -np.inf, dtype=np.float64)
    initial[0] = 0.0
    graph = HMMGraph(
        tokens=tuple(normalized_tokens),
        data_level=data_level,
        states=tuple(states),
        initial_log_probs=initial,
        transition_log_probs=transition,
        final_log_probs=final,
        transition_arc_types=arc_types,
        final_arc_types=final_types,
    )
    graph.validate()
    return graph


def transition_parameters_from_graph(graph: HMMGraph, *, num_states: int) -> np.ndarray:
    """Extract one normalized [self, advance, exit] row per referenced model state."""
    if num_states <= 0:
        raise GraphError("num_states must be positive")
    parameters = np.zeros((num_states, 3), dtype=np.float64)
    observed = np.zeros(num_states, dtype=bool)
    for node, state_id in enumerate(graph.transition_state_ids):
        if state_id < 0 or state_id >= num_states:
            raise GraphError(f"Transition state ID {state_id} is outside configured model")
        category_mass = np.zeros(3, dtype=np.float64)
        row_mask = np.isfinite(graph.transition_log_probs[node])
        for category in range(3):
            category_mass[category] += np.exp(
                graph.transition_log_probs[node, row_mask & (graph.transition_arc_types[node] == category)]
            ).sum()
        if np.isfinite(graph.final_log_probs[node]):
            category_mass[graph.final_arc_types[node]] += np.exp(graph.final_log_probs[node])
        if not observed[state_id]:
            parameters[state_id] = category_mass
            observed[state_id] = True
        elif not np.allclose(parameters[state_id], category_mass, atol=1e-10, rtol=0.0):
            raise GraphError(f"Transition topology differs for tied source state {state_id}")
    return parameters


def _reachable(transition: np.ndarray, *, starts: np.ndarray) -> set[int]:
    visited = set(int(node) for node in starts)
    queue = deque(visited)
    while queue:
        source = queue.popleft()
        for target in np.flatnonzero(np.isfinite(transition[source])):
            target = int(target)
            if target not in visited:
                visited.add(target)
                queue.append(target)
    return visited


def _reverse_reachable(transition: np.ndarray, finals: set[int]) -> set[int]:
    visited = set(finals)
    queue = deque(finals)
    while queue:
        target = queue.popleft()
        for source in np.flatnonzero(np.isfinite(transition[:, target])):
            source = int(source)
            if source not in visited:
                visited.add(source)
                queue.append(source)
    return visited


def _logsumexp(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return -math.inf
    maximum = float(finite.max())
    return maximum + math.log(float(np.exp(finite - maximum).sum()))
