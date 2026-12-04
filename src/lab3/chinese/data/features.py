"""CASIA directional image features and bounded streaming PCA."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from lab3.chinese.artifacts import stable_fingerprint


class FeatureError(ValueError):
    """Raised when image features or PCA fit inputs violate their contract."""


def directional_features(frame: np.ndarray, *, gaussian_lambda: float = 8.0) -> np.ndarray:
    """Return 256 Gaussian-pooled directional Sobel features for one frame.

    Input is one binary GMM frame in ``[height=64, width=32]``. The returned
    vector is ordered direction-major, then row-major over an 8×4 spatial grid.
    """
    image = np.asarray(frame, dtype=np.float32)
    if image.shape != (64, 32):
        raise FeatureError(f"Expected one 64×32 GMM frame, got {image.shape}")
    if not np.isfinite(image).all():
        raise FeatureError("Frame pixels must be finite")
    if gaussian_lambda <= 0 or not math.isfinite(gaussian_lambda):
        raise FeatureError("gaussian_lambda must be finite and positive")

    smoothed = _correlate_axis(image, np.asarray([1.0, 2.0, 1.0], np.float32) / 4.0, axis=0)
    smoothed = _correlate_axis(smoothed, np.asarray([1.0, 2.0, 1.0], np.float32) / 4.0, axis=1)
    gradient_x, gradient_y = _sobel(smoothed)
    planes = _decompose_directions(gradient_x, gradient_y)

    radius = int(2 * gaussian_lambda)
    positions = np.arange(-radius, radius + 1, dtype=np.float64)
    gaussian_1d = np.exp(-2.0 * np.square(positions) / (gaussian_lambda**2))
    centers_y = tuple(range(4, 64, 8))
    centers_x = tuple(range(4, 32, 8))
    values = np.empty((8, len(centers_y), len(centers_x)), dtype=np.float32)
    for direction, plane in enumerate(planes):
        pooled = _separable_zero_blur(plane, gaussian_1d)
        for row_index, center_y in enumerate(centers_y):
            for column_index, center_x in enumerate(centers_x):
                values[direction, row_index, column_index] = pooled[center_y, center_x]
    values *= np.float32(4.0 / (gaussian_lambda**2))
    return values.reshape(256)


def batch_directional_features(frames: np.ndarray, *, gaussian_lambda: float = 8.0) -> np.ndarray:
    """Extract a ``[T,256]`` feature matrix from binary ``[T,64,32]`` frames."""
    values = np.asarray(frames)
    if values.ndim != 3 or values.shape[1:] != (64, 32):
        raise FeatureError(f"Expected [T,64,32] GMM frames, got {values.shape}")
    return np.stack(
        [directional_features(frame, gaussian_lambda=gaussian_lambda) for frame in values],
        axis=0,
    ) if len(values) else np.empty((0, 256), dtype=np.float32)


def _correlate_axis(values: np.ndarray, kernel: np.ndarray, *, axis: int) -> np.ndarray:
    radius = len(kernel) // 2
    pad_width = [(0, 0)] * values.ndim
    pad_width[axis] = (radius, radius)
    padded = np.pad(values, pad_width, mode="constant")
    result = np.zeros_like(values, dtype=np.float32)
    for offset, weight in enumerate(kernel):
        slices = [slice(None)] * values.ndim
        slices[axis] = slice(offset, offset + values.shape[axis])
        result += padded[tuple(slices)] * np.float32(weight)
    return result


def _sobel(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    horizontal = np.asarray(((-1, 0, 1), (-2, 0, 2), (-1, 0, 1)), dtype=np.float32)
    vertical = np.asarray(((-1, -2, -1), (0, 0, 0), (1, 2, 1)), dtype=np.float32)
    padded = np.pad(image, ((1, 1), (1, 1)), mode="constant")
    gx = np.zeros_like(image, dtype=np.float32)
    gy = np.zeros_like(image, dtype=np.float32)
    for row in range(3):
        for column in range(3):
            patch = padded[row : row + image.shape[0], column : column + image.shape[1]]
            gx += patch * horizontal[row, column]
            gy += patch * vertical[row, column]
    return gx, gy


def _decompose_directions(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    angle = np.mod(np.arctan2(gy, gx), 2.0 * np.pi)
    sector = np.floor(angle / (np.pi / 4.0)).astype(np.int8)
    sector = np.minimum(sector, 7)
    next_sector = (sector + 1) % 8
    theta_1 = sector.astype(np.float64) * (np.pi / 4.0)
    theta_2 = next_sector.astype(np.float64) * (np.pi / 4.0)
    theta_2 = np.where(next_sector == 0, 2.0 * np.pi, theta_2)
    determinant = np.sin(theta_2 - theta_1)
    first = (gx * np.sin(theta_2) - gy * np.cos(theta_2)) / determinant
    second = (gy * np.cos(theta_1) - gx * np.sin(theta_1)) / determinant
    planes = np.zeros((8, *gx.shape), dtype=np.float32)
    rows, columns = np.indices(gx.shape)
    planes[sector, rows, columns] = first
    planes[next_sector, rows, columns] += second
    return planes


def _separable_zero_blur(image: np.ndarray, weights: np.ndarray) -> np.ndarray:
    values = _correlate_axis(image, weights.astype(np.float32), axis=0)
    return _correlate_axis(values, weights.astype(np.float32), axis=1)


@dataclass(frozen=True, slots=True)
class StreamingPCA:
    """PCA fitted from ordered training batches with O(D²) working memory."""

    mean: np.ndarray
    components: np.ndarray
    eigenvalues: np.ndarray
    n_samples: int
    fit_manifest_hash: str
    fingerprint: str

    @classmethod
    def fit(
        cls,
        batches: Iterable[np.ndarray],
        *,
        n_components: int = 50,
        fit_manifest_hash: str,
        fit_split_role: str,
    ) -> "StreamingPCA":
        """Fit exact covariance PCA over batches from the caller's train split."""
        if fit_split_role != "train":
            raise FeatureError("PCA may only be fit on the training manifest")
        if not fit_manifest_hash:
            raise FeatureError("PCA fit requires the training manifest hash")
        count = 0
        mean: np.ndarray | None = None
        second_moment: np.ndarray | None = None
        dimension: int | None = None
        for batch in batches:
            values = np.asarray(batch, dtype=np.float64)
            if values.ndim != 2:
                raise FeatureError(f"PCA batches must have shape [N,D], got {values.shape}")
            if values.shape[0] == 0:
                continue
            if not np.isfinite(values).all():
                raise FeatureError("PCA input must be finite")
            if dimension is None:
                dimension = int(values.shape[1])
                if n_components < 1 or n_components > dimension:
                    raise FeatureError(f"n_components must be in [1,{dimension}]")
                mean = np.zeros(dimension, dtype=np.float64)
                second_moment = np.zeros((dimension, dimension), dtype=np.float64)
            elif values.shape[1] != dimension:
                raise FeatureError("PCA batches must use one feature dimension")

            assert mean is not None and second_moment is not None
            batch_count = values.shape[0]
            batch_mean = values.mean(axis=0)
            centered = values - batch_mean
            batch_moment = centered.T @ centered
            if count == 0:
                mean = batch_mean
                second_moment = batch_moment
                count = batch_count
                continue
            total = count + batch_count
            delta = batch_mean - mean
            second_moment += batch_moment + np.outer(delta, delta) * (count * batch_count / total)
            mean += delta * (batch_count / total)
            count = total

        if count < 2 or mean is None or second_moment is None or dimension is None:
            raise FeatureError("PCA requires at least two finite training frames")
        covariance = second_moment / (count - 1)
        covariance = (covariance + covariance.T) * 0.5
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order = np.argsort(eigenvalues)[::-1][:n_components]
        selected_values = np.maximum(eigenvalues[order], 0.0)
        components = eigenvectors[:, order].T
        for row in components:
            pivot = int(np.argmax(np.abs(row)))
            if row[pivot] < 0:
                row *= -1.0
        mean = mean.astype(np.float32)
        components = components.astype(np.float32)
        selected_values = selected_values.astype(np.float32)
        fingerprint = stable_fingerprint({
            "mean": mean.tolist(),
            "components": components.tolist(),
            "eigenvalues": selected_values.tolist(),
            "n_samples": count,
            "fit_manifest_hash": fit_manifest_hash,
        })
        return cls(mean, components, selected_values, count, fit_manifest_hash, fingerprint)

    def transform(self, values: np.ndarray) -> np.ndarray:
        """Project one feature vector or a matrix into the fitted component space."""
        array = np.asarray(values, dtype=np.float32)
        if array.ndim not in {1, 2} or array.shape[-1] != self.mean.shape[0]:
            raise FeatureError(f"Expected final feature dimension {self.mean.shape[0]}, got {array.shape}")
        if not np.isfinite(array).all():
            raise FeatureError("PCA transform input must be finite")
        return (array - self.mean) @ self.components.T
