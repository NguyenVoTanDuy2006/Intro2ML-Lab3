"""Diagonal Gaussian mixtures and log-space HMM forward/backward inference."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np


class HMMInferenceError(ValueError):
    """Raised when HMM/GMM parameters or a sequence path are invalid."""


@dataclass(frozen=True, slots=True)
class DiagonalGMM:
    """State-indexed Gaussian mixtures with diagonal covariance matrices."""

    weights: np.ndarray
    means: np.ndarray
    variances: np.ndarray

    def __post_init__(self) -> None:
        weights = np.asarray(self.weights, dtype=np.float64)
        means = np.asarray(self.means, dtype=np.float64)
        variances = np.asarray(self.variances, dtype=np.float64)
        if weights.ndim != 2:
            raise HMMInferenceError("GMM weights must have shape [states, mixtures]")
        if means.ndim != 3 or variances.shape != means.shape:
            raise HMMInferenceError("GMM means and variances must have shape [states, mixtures, dimension]")
        if means.shape[:2] != weights.shape or means.shape[-1] == 0:
            raise HMMInferenceError("GMM parameter dimensions do not match")
        if not np.isfinite(weights).all() or np.any(weights < 0):
            raise HMMInferenceError("GMM weights must be finite and non-negative")
        if not np.isfinite(means).all():
            raise HMMInferenceError("GMM means must be finite")
        if not np.isfinite(variances).all() or np.any(variances <= 0):
            raise HMMInferenceError("GMM variances must be finite and positive")
        if not np.allclose(weights.sum(axis=1), np.ones(weights.shape[0]), atol=1e-8, rtol=0.0):
            raise HMMInferenceError("GMM mixture weights must sum to one per state")
        object.__setattr__(self, "weights", weights)
        object.__setattr__(self, "means", means)
        object.__setattr__(self, "variances", variances)

    @property
    def num_states(self) -> int:
        return int(self.weights.shape[0])

    @property
    def num_mixtures(self) -> int:
        return int(self.weights.shape[1])

    @property
    def dimension(self) -> int:
        return int(self.means.shape[2])

    def component_log_prob(
        self,
        features: np.ndarray,
        *,
        state_ids: Sequence[int] | np.ndarray | None = None,
        state_chunk_size: int = 128,
    ) -> np.ndarray:
        """Return per-component log densities shaped ``[T,S_requested,M]``."""
        values = _features(features, self.dimension)
        selected = _state_ids(state_ids, self.num_states)
        if state_chunk_size <= 0:
            raise HMMInferenceError("state_chunk_size must be positive")
        output = np.empty((values.shape[0], len(selected), self.num_mixtures), dtype=np.float64)
        constant = self.dimension * math.log(2.0 * math.pi)
        for start in range(0, len(selected), state_chunk_size):
            end = min(start + state_chunk_size, len(selected))
            ids = selected[start:end]
            variances = self.variances[ids]
            means = self.means[ids]
            log_determinant = np.log(variances).sum(axis=-1)
            difference = values[:, None, None, :] - means[None, :, :, :]
            mahalanobis = (np.square(difference) / variances[None, :, :, :]).sum(axis=-1)
            output[:, start:end] = -0.5 * (
                constant + log_determinant[None, :, :] + mahalanobis
            )
        return output

    def log_prob(
        self,
        features: np.ndarray,
        *,
        state_ids: Sequence[int] | np.ndarray | None = None,
        state_chunk_size: int = 128,
    ) -> np.ndarray:
        """Return GMM state log densities shaped ``[T,S_requested]``."""
        selected = _state_ids(state_ids, self.num_states)
        components = self.component_log_prob(
            features, state_ids=selected, state_chunk_size=state_chunk_size
        )
        weights = self.weights[selected]
        log_weights = np.full(weights.shape, -np.inf, dtype=np.float64)
        np.log(weights, out=log_weights, where=weights > 0)
        return np.logaddexp.reduce(components + log_weights[None, :, :], axis=-1)


@dataclass(frozen=True, slots=True)
class ForwardBackwardResult:
    log_likelihood: float
    log_alpha: np.ndarray
    log_beta: np.ndarray
    posterior: np.ndarray
    transition_counts: np.ndarray
    final_counts: np.ndarray


def forward_backward(
    log_emissions: np.ndarray,
    transition_log_probs: np.ndarray,
    initial_log_probs: np.ndarray,
    final_log_probs: np.ndarray,
) -> ForwardBackwardResult:
    """Compute exact state and transition posteriors in the log domain."""
    emissions = np.asarray(log_emissions, dtype=np.float64)
    transitions = np.asarray(transition_log_probs, dtype=np.float64)
    initial = np.asarray(initial_log_probs, dtype=np.float64)
    final = np.asarray(final_log_probs, dtype=np.float64)
    if emissions.ndim != 2 or emissions.shape[0] == 0 or emissions.shape[1] == 0:
        raise HMMInferenceError("log_emissions must have non-empty shape [T,S]")
    n_frames, n_states = emissions.shape
    if transitions.shape != (n_states, n_states) or initial.shape != (n_states,) or final.shape != (n_states,):
        raise HMMInferenceError("HMM probability dimensions must match emission state count")
    for name, values in (("emissions", emissions), ("transitions", transitions), ("initial", initial), ("final", final)):
        if np.isnan(values).any() or np.isposinf(values).any():
            raise HMMInferenceError(f"HMM {name} contain invalid log probabilities")
    if not np.isfinite(initial).any() or not np.isfinite(final).any():
        raise HMMInferenceError("HMM must define at least one initial and final state")
    if not np.isclose(_logsumexp(initial), 0.0, atol=1e-8):
        raise HMMInferenceError("Initial probabilities must sum to one")
    outgoing = np.exp(transitions).sum(axis=1) + np.exp(final)
    if not np.allclose(outgoing, np.ones(n_states), atol=1e-8, rtol=0.0):
        raise HMMInferenceError("Outgoing transition plus final probabilities must sum to one")

    alpha = np.full((n_frames, n_states), -np.inf, dtype=np.float64)
    alpha[0] = initial + emissions[0]
    for frame in range(1, n_frames):
        alpha[frame] = np.logaddexp.reduce(alpha[frame - 1][:, None] + transitions, axis=0) + emissions[frame]
    log_likelihood = _logsumexp(alpha[-1] + final)
    if not np.isfinite(log_likelihood):
        raise HMMInferenceError("No complete HMM path explains this sequence")

    beta = np.full((n_frames, n_states), -np.inf, dtype=np.float64)
    beta[-1] = final
    for frame in range(n_frames - 2, -1, -1):
        beta[frame] = np.logaddexp.reduce(
            transitions + emissions[frame + 1][None, :] + beta[frame + 1][None, :], axis=1
        )
    posterior = np.exp(alpha + beta - log_likelihood)
    final_counts = np.exp(alpha[-1] + final - log_likelihood)
    transition_counts = np.zeros((n_states, n_states), dtype=np.float64)
    for frame in range(n_frames - 1):
        log_xi = (
            alpha[frame][:, None]
            + transitions
            + emissions[frame + 1][None, :]
            + beta[frame + 1][None, :]
            - log_likelihood
        )
        transition_counts += np.exp(log_xi)
    return ForwardBackwardResult(log_likelihood, alpha, beta, posterior, transition_counts, final_counts)


def _features(features: np.ndarray, dimension: int) -> np.ndarray:
    values = np.asarray(features, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] != dimension:
        raise HMMInferenceError(f"Features must have non-empty shape [T,{dimension}]")
    if not np.isfinite(values).all():
        raise HMMInferenceError("Features must be finite")
    return values


def _state_ids(state_ids: Sequence[int] | np.ndarray | None, num_states: int) -> np.ndarray:
    ids = np.arange(num_states, dtype=np.int64) if state_ids is None else np.asarray(state_ids, dtype=np.int64)
    if ids.ndim != 1 or np.any(ids < 0) or np.any(ids >= num_states):
        raise HMMInferenceError("Requested state_ids must be a vector within model range")
    return ids


def _logsumexp(values: np.ndarray) -> float:
    return float(np.logaddexp.reduce(np.asarray(values, dtype=np.float64).ravel()))
