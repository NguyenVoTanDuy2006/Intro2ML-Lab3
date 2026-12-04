"""Viterbi decoding over a language-model-free lexical PHMM network."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

import numpy as np

from lab3.chinese.hmm.graph import GARBAGE_ROLES, STATES_PER_MODEL


PREDICTED_UNKNOWN = "\ufff1"


class DecoderError(ValueError):
    """Raised when free-decoder inputs or paths are invalid."""


def cnn_logits_to_decoder_scores(
    logits: np.ndarray,
    *,
    state_log_priors: np.ndarray | None = None,
) -> np.ndarray:
    """Convert CNN logits to PHMM log-likelihood scores.

    CNN training estimates state posteriors with cross-entropy. The decoder
    consumes emission likelihoods, so inference uses log-softmax and subtracts
    the M1 tied-state log priors before applying the shared PHMM graph.
    """
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or not values.shape[0] or not values.shape[1]:
        raise DecoderError("CNN logits must have non-empty shape [T, tied_states]")
    if not np.isfinite(values).all():
        raise DecoderError("CNN logits must be finite")
    maximum = values.max(axis=1, keepdims=True)
    log_normalizer = maximum + np.log(np.exp(values - maximum).sum(axis=1, keepdims=True))
    scores = values - log_normalizer
    if state_log_priors is not None:
        priors = np.asarray(state_log_priors, dtype=np.float64)
        if priors.ndim != 1 or len(priors) != values.shape[1] or not np.isfinite(priors).all():
            raise DecoderError("state_log_priors must be finite [tied_states]")
        scores = scores - priors[None, :]
    return scores


@dataclass(frozen=True, slots=True)
class DecodeResult:
    tokens: tuple[str, ...]
    text: str
    state_path: np.ndarray
    emission_state_ids: np.ndarray
    garbage_roles: tuple[str, ...]
    score: float


def decode_free(
    state_log_scores: np.ndarray,
    vocabulary: Sequence[str],
    *,
    state_map: Sequence[int] | np.ndarray | None = None,
    transition_parameters: np.ndarray | None = None,
    insertion_penalty: float = 0.0,
) -> DecodeResult:
    """Decode a line without reference text, writer IDs, or a language model.

    The lexical network permits any next character with zero additive arc
    weight. It requires line-start and line-end models, permits an optional
    short-gap model between content tokens, and allows the unknown garbage
    model as a content token. The four garbage roles are removed from text.
    """
    scores = np.asarray(state_log_scores, dtype=np.float64)
    lexical_classes = tuple(str(token) for token in vocabulary)
    if scores.ndim != 2 or scores.shape[0] == 0 or scores.shape[1] == 0:
        raise DecoderError("state_log_scores must have non-empty shape [T, emission_states]")
    if np.isnan(scores).any() or np.isposinf(scores).any():
        raise DecoderError("state_log_scores cannot contain NaN or positive infinity")
    if not lexical_classes or any(not token for token in lexical_classes):
        raise DecoderError("vocabulary must contain non-empty lexical tokens")
    original_emission_count = len(lexical_classes) * STATES_PER_MODEL + len(GARBAGE_ROLES) * STATES_PER_MODEL
    mapping = np.arange(original_emission_count, dtype=np.int64) if state_map is None else np.asarray(state_map, dtype=np.int64)
    if mapping.ndim != 1 or len(mapping) < original_emission_count:
        raise DecoderError("state_map must cover every lexical and garbage emission ID")
    if np.any(mapping[:original_emission_count] < 0) or np.any(mapping[:original_emission_count] >= scores.shape[1]):
        raise DecoderError("state_map contains an emission ID outside score dimensions")
    if not np.isfinite(insertion_penalty):
        raise DecoderError("insertion_penalty must be finite")
    transition_table = None if transition_parameters is None else np.asarray(transition_parameters, dtype=np.float64)
    if transition_table is not None:
        if (
            transition_table.ndim != 2 or transition_table.shape[1] != 3
            or not np.isfinite(transition_table).all() or np.any(transition_table < 0)
        ):
            raise DecoderError("transition_parameters must be finite non-negative [states,3]")

    num_lexical = len(lexical_classes)
    num_models = num_lexical + len(GARBAGE_ROLES)
    emission_ids = np.empty((num_models, STATES_PER_MODEL), dtype=np.int64)
    for lexical_id in range(num_lexical):
        for position in range(STATES_PER_MODEL):
            emission_ids[lexical_id, position] = mapping[lexical_id * STATES_PER_MODEL + position]
    for role_id, _role in enumerate(GARBAGE_ROLES):
        model_id = num_lexical + role_id
        for position in range(STATES_PER_MODEL):
            original_id = num_lexical * STATES_PER_MODEL + role_id * STATES_PER_MODEL + position
            emission_ids[model_id, position] = mapping[original_id]

    start_model = num_lexical + GARBAGE_ROLES.index("line_start")
    end_model = num_lexical + GARBAGE_ROLES.index("line_end")
    gap_model = num_lexical + GARBAGE_ROLES.index("short_gap")
    unknown_model = num_lexical + GARBAGE_ROLES.index("unknown")
    content_models = np.asarray([*range(num_lexical), unknown_model], dtype=np.int64)
    log_half = math.log(0.5)

    def original_state_id(model_id: int, position: int) -> int:
        if model_id < num_lexical:
            return model_id * STATES_PER_MODEL + position
        role_id = model_id - num_lexical
        return num_lexical * STATES_PER_MODEL + role_id * STATES_PER_MODEL + position

    def transition_log(model_id: int, position: int, category: int, default_probability: float) -> float:
        if transition_table is None:
            probability = default_probability
        else:
            state_id = original_state_id(model_id, position)
            if state_id >= len(transition_table) or transition_table[state_id].sum() <= 0:
                probability = default_probability
            else:
                probability = float(transition_table[state_id, category])
        return -np.inf if probability <= 0 else math.log(probability)

    def default_self(model_id: int, position: int) -> float:
        return 0.0 if model_id == gap_model else 0.5

    def default_advance(model_id: int, position: int) -> float:
        return 0.5

    def default_exit(model_id: int, position: int) -> float:
        return 1.0 if model_id == gap_model and position == STATES_PER_MODEL - 1 else 0.5

    log_start_transition = transition_log(start_model, STATES_PER_MODEL - 1, 2, 0.5)
    log_gap_exit = transition_log(gap_model, STATES_PER_MODEL - 1, 2, 1.0)

    frames = scores.shape[0]
    total_states = num_models * STATES_PER_MODEL
    backpointers = np.full((frames, total_states), -1, dtype=np.int32)
    previous = np.full((num_models, STATES_PER_MODEL), -np.inf, dtype=np.float64)
    first_state_emission = scores[0, emission_ids[start_model, 0]]
    previous[start_model, 0] = first_state_emission

    for frame in range(1, frames):
        current = np.full_like(previous, -np.inf)
        predecessor = np.full((num_models, STATES_PER_MODEL), -1, dtype=np.int32)
        frame_emissions = scores[frame, emission_ids]

        for model_id in range(num_models):
            if model_id == gap_model:
                for position in range(1, STATES_PER_MODEL):
                    advance_log = transition_log(model_id, position - 1, 1, default_advance(model_id, position - 1))
                    source = previous[model_id, position - 1] + advance_log
                    current[model_id, position] = source + frame_emissions[model_id, position]
                    predecessor[model_id, position] = model_id * STATES_PER_MODEL + position - 1
            else:
                for position in range(1, STATES_PER_MODEL):
                    self_log = transition_log(model_id, position, 0, default_self(model_id, position))
                    advance_log = transition_log(model_id, position - 1, 1, default_advance(model_id, position - 1))
                    self_score = previous[model_id, position] + self_log
                    advance_score = previous[model_id, position - 1] + advance_log
                    if self_score >= advance_score:
                        current[model_id, position] = self_score + frame_emissions[model_id, position]
                        predecessor[model_id, position] = model_id * STATES_PER_MODEL + position
                    else:
                        current[model_id, position] = advance_score + frame_emissions[model_id, position]
                        predecessor[model_id, position] = model_id * STATES_PER_MODEL + position - 1

        # State zero of standard five-state models can self-loop. The gap model
        # has no self-loop and is entered only from a content model's final state.
        for model_id in range(num_models):
            if model_id == gap_model:
                continue
            self_log = transition_log(model_id, 0, 0, default_self(model_id, 0))
            self_score = previous[model_id, 0] + self_log
            current[model_id, 0] = self_score + frame_emissions[model_id, 0]
            predecessor[model_id, 0] = model_id * STATES_PER_MODEL

        content_last = previous[content_models, STATES_PER_MODEL - 1]
        content_exit_logs = np.asarray([
            transition_log(int(model_id), STATES_PER_MODEL - 1, 2, 0.5)
            for model_id in content_models
        ])
        direct_scores = content_last + content_exit_logs + log_half + insertion_penalty
        content_source_local = int(np.argmax(direct_scores))
        content_source = int(content_models[content_source_local]) * STATES_PER_MODEL + STATES_PER_MODEL - 1
        direct_best = float(direct_scores[content_source_local])
        gap_scores = content_last + content_exit_logs + log_half
        gap_source_local = int(np.argmax(gap_scores))
        gap_source = int(content_models[gap_source_local]) * STATES_PER_MODEL + STATES_PER_MODEL - 1
        gap_best = float(gap_scores[gap_source_local])
        line_end_scores = content_last + content_exit_logs
        line_end_source_local = int(np.argmax(line_end_scores))
        line_end_source = int(content_models[line_end_source_local]) * STATES_PER_MODEL + STATES_PER_MODEL - 1
        line_end_best = float(line_end_scores[line_end_source_local])
        candidates = [
            (float(previous[start_model, STATES_PER_MODEL - 1] + log_start_transition),
             start_model * STATES_PER_MODEL + STATES_PER_MODEL - 1),
            (direct_best, content_source),
            (float(previous[gap_model, STATES_PER_MODEL - 1] + log_gap_exit),
             gap_model * STATES_PER_MODEL + STATES_PER_MODEL - 1),
        ]
        entry_score, entry_source = max(candidates, key=lambda item: (item[0], -item[1]))
        for model_id in content_models:
            model_id = int(model_id)
            external_score = entry_score
            if external_score > current[model_id, 0] - frame_emissions[model_id, 0]:
                current[model_id, 0] = external_score + frame_emissions[model_id, 0]
                predecessor[model_id, 0] = entry_source

        # Content may finish into a line-end model or enter a short gap.
        line_end_entry = line_end_best
        if line_end_entry > current[end_model, 0] - frame_emissions[end_model, 0]:
            current[end_model, 0] = line_end_entry + frame_emissions[end_model, 0]
            predecessor[end_model, 0] = line_end_source
        if gap_best > -np.inf:
            current[gap_model, 0] = gap_best + frame_emissions[gap_model, 0]
            predecessor[gap_model, 0] = gap_source

        backpointers[frame] = predecessor.reshape(-1)
        previous = current

    final_score = float(
        previous[end_model, STATES_PER_MODEL - 1]
        + transition_log(end_model, STATES_PER_MODEL - 1, 2, 0.5)
    )
    if not np.isfinite(final_score):
        raise DecoderError("No complete line path explains the supplied state scores")
    state_path = np.empty(frames, dtype=np.int64)
    state_path[-1] = end_model * STATES_PER_MODEL + STATES_PER_MODEL - 1
    for frame in range(frames - 1, 0, -1):
        predecessor = int(backpointers[frame, state_path[frame]])
        if predecessor < 0:
            raise DecoderError(f"Free-decoder backtrace failed at frame {frame}")
        state_path[frame - 1] = predecessor

    tokens: list[str] = []
    garbage_roles: list[str] = []
    for frame, flat_state in enumerate(state_path):
        model_id, position = divmod(int(flat_state), STATES_PER_MODEL)
        if position != 0:
            continue
        if frame > 0:
            previous_model, previous_position = divmod(int(state_path[frame - 1]), STATES_PER_MODEL)
            if previous_model == model_id and previous_position == 0:
                continue
        if model_id < num_lexical:
            tokens.append(lexical_classes[model_id])
        else:
            role = GARBAGE_ROLES[model_id - num_lexical]
            garbage_roles.append(role)
            if role == "unknown":
                tokens.append(PREDICTED_UNKNOWN)
    return DecodeResult(
        tuple(tokens), "".join(tokens), state_path,
        emission_ids.reshape(-1)[state_path], tuple(garbage_roles), final_score,
    )
