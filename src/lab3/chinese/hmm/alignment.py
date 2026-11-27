"""Transcript-constrained Viterbi alignment for HMM/PHMM graphs."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lab3.chinese.hmm.graph import HMMGraph


class AlignmentError(ValueError):
    """Raised when a transcript graph cannot align the supplied frames."""


@dataclass(frozen=True, slots=True)
class AlignmentResult:
    state_path: np.ndarray
    emission_state_ids: np.ndarray
    score: float


@dataclass(frozen=True, slots=True)
class StatePriorResult:
    counts: np.ndarray
    log_priors: np.ndarray


def viterbi_align(state_log_scores: np.ndarray, graph: HMMGraph) -> AlignmentResult:
    """Find the best transcript-constrained emitting-state path.

    Scores are indexed by global emission ID. The returned ``state_path`` has
    one graph-node index per frame; ``emission_state_ids`` maps those nodes to
    the exact M0/M1 labels used by the downstream frame classifier.
    """
    scores = np.asarray(state_log_scores, dtype=np.float64)
    if scores.ndim != 2 or scores.shape[0] == 0 or scores.shape[1] == 0:
        raise AlignmentError("state_log_scores must have non-empty shape [T, emission_states]")
    if np.isnan(scores).any() or np.isposinf(scores).any():
        raise AlignmentError("state_log_scores cannot contain NaN or positive infinity")
    graph.validate()
    emission_ids = graph.emission_state_ids
    if np.any(emission_ids < 0) or np.any(emission_ids >= scores.shape[1]):
        raise AlignmentError("Transcript graph references an emission ID outside score dimensions")
    emissions = scores[:, emission_ids]
    frames, graph_states = emissions.shape
    alpha = graph.initial_log_probs + emissions[0]
    backpointers = np.full((frames, graph_states), -1, dtype=np.int32)
    for frame in range(1, frames):
        candidates = alpha[:, None] + graph.transition_log_probs
        backpointers[frame] = np.argmax(candidates, axis=0)
        alpha = np.max(candidates, axis=0) + emissions[frame]
    terminal = alpha + graph.final_log_probs
    final_state = int(np.argmax(terminal))
    best_score = float(terminal[final_state])
    if not np.isfinite(best_score):
        raise AlignmentError("No complete transcript-constrained state path explains this sequence")
    path = np.empty(frames, dtype=np.int64)
    path[-1] = final_state
    for frame in range(frames - 1, 0, -1):
        path[frame - 1] = backpointers[frame, path[frame]]
        if path[frame - 1] < 0:
            raise AlignmentError(f"Viterbi backtrace failed at frame {frame}")
    return AlignmentResult(path, emission_ids[path], best_score)


def estimate_state_priors(
    alignments: np.ndarray,
    *,
    num_states: int,
    smoothing: float = 1e-8,
) -> StatePriorResult:
    """Estimate normalized tied-state frequencies from training alignments."""
    labels = np.asarray(alignments, dtype=np.int64)
    if labels.ndim not in {1, 2} or labels.size == 0:
        raise AlignmentError("alignments must contain at least one state label")
    if num_states <= 0 or smoothing <= 0 or not np.isfinite(smoothing):
        raise AlignmentError("num_states and smoothing must be finite and positive")
    if np.any(labels < 0) or np.any(labels >= num_states):
        raise AlignmentError("alignment contains a state label outside the configured range")
    counts = np.bincount(labels.ravel(), minlength=num_states).astype(np.float64)
    probabilities = counts + smoothing
    probabilities /= probabilities.sum()
    return StatePriorResult(counts, np.log(probabilities))
