"""Float64 posterior moments stored one PHMM position per shard."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field

import numpy as np

from lab3.chinese.hmm.em import TrainingSequence
from lab3.chinese.hmm.gmm import DiagonalGMM, HMMInferenceError, forward_backward


class StatisticsError(ValueError):
    """Raised for invalid posterior-statistics inputs."""


@dataclass(slots=True)
class StateMomentShard:
    """Occupancy, first moment, and full second moment for one HMM position.

    Lexical emission IDs follow ``lexical_id * num_positions + position``.
    Keeping one position per instance bounds memory for the five 50×50 M1
    sufficient-statistic shards.
    """

    num_lexical_classes: int
    dimension: int
    position: int
    num_positions: int = 5
    occupancy: np.ndarray = field(init=False, repr=False)
    first_moment: np.ndarray = field(init=False, repr=False)
    second_moment: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.num_lexical_classes <= 0 or self.dimension <= 0 or self.num_positions <= 0:
            raise StatisticsError("class count, dimension, and position count must be positive")
        if not 0 <= self.position < self.num_positions:
            raise StatisticsError("position is outside the configured HMM state positions")
        self.occupancy = np.zeros(self.num_lexical_classes, dtype=np.float64)
        self.first_moment = np.zeros((self.num_lexical_classes, self.dimension), dtype=np.float64)
        self.second_moment = np.zeros(
            (self.num_lexical_classes, self.dimension, self.dimension), dtype=np.float64
        )

    def update(
        self,
        features: np.ndarray,
        posterior: np.ndarray,
        emission_state_ids: np.ndarray,
    ) -> None:
        """Accumulate posterior-weighted moments for matching lexical states.

        ``posterior`` is `[T, graph_nodes]`; repeated transcript nodes that
        share an emission ID are summed before updating that lexical class.
        Garbage states and other HMM positions are ignored.
        """
        values = np.asarray(features, dtype=np.float64)
        weights = np.asarray(posterior, dtype=np.float64)
        state_ids = np.asarray(emission_state_ids, dtype=np.int64)
        if values.ndim != 2 or values.shape[1] != self.dimension or values.shape[0] == 0:
            raise StatisticsError(f"features must be non-empty [T,{self.dimension}]")
        if weights.ndim != 2 or weights.shape[0] != values.shape[0]:
            raise StatisticsError("posterior must have shape [T, graph_nodes]")
        if state_ids.shape != (weights.shape[1],):
            raise StatisticsError("emission_state_ids must match posterior graph nodes")
        if not np.isfinite(values).all() or not np.isfinite(weights).all() or np.any(weights < 0):
            raise StatisticsError("features and posterior weights must be finite; weights non-negative")
        lexical_limit = self.num_lexical_classes * self.num_positions
        selected_ids = np.unique(state_ids[
            (state_ids >= 0)
            & (state_ids < lexical_limit)
            & (state_ids % self.num_positions == self.position)
        ])
        for emission_id in selected_ids:
            class_id = int(emission_id // self.num_positions)
            columns = np.flatnonzero(state_ids == emission_id)
            state_weight = weights[:, columns].sum(axis=1)
            occupancy = float(state_weight.sum(dtype=np.float64))
            if occupancy == 0:
                continue
            self.occupancy[class_id] += occupancy
            self.first_moment[class_id] += state_weight @ values
            weighted_values = values * state_weight[:, None]
            second = values.T @ weighted_values
            self.second_moment[class_id] += (second + second.T) * 0.5


def merge_arrays(shard: StateMomentShard) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return detached occupancy/first/second-moment arrays for scoring."""
    return shard.occupancy.copy(), shard.first_moment.copy(), shard.second_moment.copy()


def accumulate_tying_statistics(
    model: DiagonalGMM,
    sequences: Iterable[TrainingSequence]
    | Callable[[], Iterable[TrainingSequence]],
    *,
    num_lexical_classes: int,
    num_positions: int = 5,
    transition_parameters: np.ndarray | None = None,
) -> tuple[StateMomentShard, ...]:
    """Run one M0 posterior pass and return full-covariance position shards."""
    if num_lexical_classes <= 0 or num_positions <= 0:
        raise StatisticsError("lexical class and position counts must be positive")
    if model.dimension <= 0 or model.num_states < num_lexical_classes * num_positions:
        raise StatisticsError("M0 model is too small for the configured lexical states")
    shards = tuple(
        StateMomentShard(num_lexical_classes, model.dimension, position, num_positions)
        for position in range(num_positions)
    )
    count = 0
    sequence_iter = sequences() if callable(sequences) else sequences
    for sequence in sequence_iter:
        graph = sequence.graph if transition_parameters is None else sequence.graph.with_transition_parameters(transition_parameters)
        emission_ids = graph.emission_state_ids
        if np.any(emission_ids >= model.num_states):
            raise StatisticsError("Transcript graph references a state outside the M0 model")
        log_emissions = model.log_prob(sequence.features, state_ids=emission_ids)
        try:
            posterior = forward_backward(
                log_emissions,
                graph.transition_log_probs,
                graph.initial_log_probs,
                graph.final_log_probs,
            )
        except HMMInferenceError as exc:
            raise StatisticsError(f"Cannot accumulate M0 posterior statistics: {exc}") from exc
        for shard in shards:
            shard.update(sequence.features, posterior.posterior, emission_ids)
        count += 1
    if count == 0:
        raise StatisticsError("At least one training sequence is required for tying statistics")
    return shards
