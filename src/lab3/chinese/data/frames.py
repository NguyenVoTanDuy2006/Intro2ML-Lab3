"""Synchronized image and feature frames for CASIA character and line samples."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from PIL import Image

from lab3.chinese.artifacts import stable_fingerprint


class FrameExtractionError(ValueError):
    """Raised when a source image cannot be normalized into aligned frames."""


@dataclass(frozen=True, slots=True)
class FramePlan:
    frame_indices: tuple[int, ...]
    centers: tuple[tuple[int, int], ...]
    cnn_frames: np.ndarray
    gmm_frames: np.ndarray
    sequence_length: int
    preprocessing_hash: str
    status: str
    normalized_gray: np.ndarray
    centerline: np.ndarray


def build_frame_plan(
    image: Any,
    *,
    data_level: Literal["line", "character"],
    frame_step: int = 3,
    normalized_height: int = 60,
    horizontal_margin: int = 40,
    vertical_margin: int = 100,
) -> FramePlan:
    """Normalize one grayscale CASIA image and extract synchronized 80×40 crops.

    The GMM branch receives binary crops resized to 64×32. The CNN/SEN branch
    receives inverted grayscale crops resized to 40×40 with a four-pixel zero
    margin, yielding 48×48 input. Both outputs use the same frame centers.
    """
    if data_level not in {"line", "character"}:
        raise FrameExtractionError("data_level must be 'line' or 'character'")
    if frame_step <= 0 or normalized_height <= 0:
        raise FrameExtractionError("frame_step and normalized_height must be positive")

    gray = np.asarray(image)
    if gray.ndim != 2:
        raise FrameExtractionError(f"Expected a 2D grayscale image, got shape {gray.shape}")
    if gray.size == 0:
        raise FrameExtractionError("Image must contain at least one pixel")
    if gray.dtype != np.uint8:
        if not np.issubdtype(gray.dtype, np.number) or np.any(~np.isfinite(gray)):
            raise FrameExtractionError("Image pixels must be finite numeric values")
        gray = np.clip(gray, 0, 255).astype(np.uint8)

    ink_mask = _otsu_ink_mask(gray)
    if not np.any(ink_mask):
        return _empty_plan(data_level, frame_step, normalized_height)

    ink_rows, ink_columns = np.nonzero(ink_mask)
    top = int(ink_rows.min())
    bottom = int(ink_rows.max()) + 1
    left = int(ink_columns.min())
    right = int(ink_columns.max()) + 1
    gray_crop = gray[top:bottom, left:right]
    mask_crop = ink_mask[top:bottom, left:right]
    crop_height, crop_width = gray_crop.shape
    normalized_width = max(
        1,
        int(math.floor(normalized_height * crop_width / crop_height + 0.5)),
    )

    gray_image = Image.fromarray(gray_crop).resize(
        (normalized_width, normalized_height), Image.Resampling.BILINEAR
    )
    gray_normalized = 1.0 - np.asarray(gray_image, dtype=np.float32) / 255.0
    mask_image = Image.fromarray(mask_crop.astype(np.uint8) * 255).resize(
        (normalized_width, normalized_height), Image.Resampling.NEAREST
    )
    mask_normalized = np.asarray(mask_image, dtype=np.uint8) > 0

    if data_level == "character" and normalized_width < 13:
        total_padding = 13 - normalized_width
        pad_left = total_padding // 2
        pad_right = total_padding - pad_left
        gray_normalized = np.pad(gray_normalized, ((0, 0), (pad_left, pad_right)))
        mask_normalized = np.pad(mask_normalized, ((0, 0), (pad_left, pad_right)))
        normalized_width = 13

    if data_level == "line":
        centerline = _line_centerline(mask_normalized)
        x_centers = range(-20, normalized_width + 20, frame_step)
        relative_centers = [
            (x, int(np.rint(centerline[min(max(x, 0), normalized_width - 1)])))
            for x in x_centers
        ]
    else:
        y_center = normalized_height // 2
        centerline = np.full(normalized_width, y_center, dtype=np.float64)
        relative_centers = [
            (x, y_center) for x in range(0, normalized_width, frame_step)
        ]

    gray_canvas = np.pad(
        gray_normalized,
        ((vertical_margin, vertical_margin), (horizontal_margin, horizontal_margin)),
        mode="constant",
    )
    mask_canvas = np.pad(
        mask_normalized,
        ((vertical_margin, vertical_margin), (horizontal_margin, horizontal_margin)),
        mode="constant",
    )
    centers = tuple(
        (x + horizontal_margin, y + vertical_margin)
        for x, y in relative_centers
    )

    cnn_frames = np.empty((len(centers), 1, 48, 48), dtype=np.float32)
    gmm_frames = np.empty((len(centers), 64, 32), dtype=np.float32)
    for index, (center_x, center_y) in enumerate(centers):
        gray_window = _crop_with_zero(gray_canvas, center_x, center_y, 80, 40)
        mask_window = _crop_with_zero(mask_canvas, center_x, center_y, 80, 40)
        cnn_frames[index, 0] = _resize_gray_with_margin(gray_window)
        gmm_frames[index] = _resize_binary(mask_window)

    parameters = {
        "data_level": data_level,
        "frame_step": frame_step,
        "normalized_height": normalized_height,
        "horizontal_margin": horizontal_margin,
        "vertical_margin": vertical_margin,
        "otsu": "dark-pixels-inclusive",
        "centerline_window": 15,
    }
    return FramePlan(
        frame_indices=tuple(range(len(centers))),
        centers=centers,
        cnn_frames=cnn_frames,
        gmm_frames=gmm_frames,
        sequence_length=len(centers),
        preprocessing_hash=stable_fingerprint(parameters),
        status="ok",
        normalized_gray=gray_normalized.astype(np.float32, copy=False),
        centerline=centerline.astype(np.float32, copy=False),
    )


def _otsu_ink_mask(gray: np.ndarray) -> np.ndarray:
    if np.all(gray == 255):
        return np.zeros(gray.shape, dtype=bool)
    histogram = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = float(gray.size)
    weighted_total = float(np.dot(np.arange(256, dtype=np.float64), histogram))
    background_count = 0.0
    background_weight = 0.0
    best_threshold = 0
    best_variance = -1.0
    for threshold in range(256):
        background_count += histogram[threshold]
        if background_count == 0:
            continue
        foreground_count = total - background_count
        if foreground_count == 0:
            break
        background_weight += threshold * histogram[threshold]
        background_mean = background_weight / background_count
        foreground_mean = (weighted_total - background_weight) / foreground_count
        variance = background_count * foreground_count * (background_mean - foreground_mean) ** 2
        if variance > best_variance:
            best_variance = variance
            best_threshold = threshold
    return gray <= best_threshold


def _line_centerline(mask: np.ndarray) -> np.ndarray:
    height, width = mask.shape
    columns = np.flatnonzero(mask.any(axis=0))
    if len(columns) == 0:
        return np.full(width, height / 2, dtype=np.float64)
    medians = np.asarray(
        [np.median(np.flatnonzero(mask[:, column])) for column in columns],
        dtype=np.float64,
    )
    centerline = np.interp(np.arange(width), columns, medians)
    radius = 7
    padded = np.pad(centerline, (radius, radius), mode="edge")
    return np.asarray(
        [np.median(padded[index : index + 2 * radius + 1]) for index in range(width)],
        dtype=np.float64,
    )


def _crop_with_zero(
    image: np.ndarray,
    center_x: int,
    center_y: int,
    height: int,
    width: int,
) -> np.ndarray:
    y0, x0 = center_y - height // 2, center_x - width // 2
    y1, x1 = y0 + height, x0 + width
    output = np.zeros((height, width), dtype=image.dtype)
    src_y0, src_x0 = max(y0, 0), max(x0, 0)
    src_y1, src_x1 = min(y1, image.shape[0]), min(x1, image.shape[1])
    if src_y1 > src_y0 and src_x1 > src_x0:
        dst_y0, dst_x0 = src_y0 - y0, src_x0 - x0
        output[
            dst_y0 : dst_y0 + (src_y1 - src_y0),
            dst_x0 : dst_x0 + (src_x1 - src_x0),
        ] = image[src_y0:src_y1, src_x0:src_x1]
    return output


def _resize_gray_with_margin(window: np.ndarray) -> np.ndarray:
    source = Image.fromarray(np.clip(window * 255.0, 0, 255).astype(np.uint8))
    resized = source.resize((40, 40), Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.float32) / 255.0
    return np.pad(pixels, ((4, 4), (4, 4)), mode="constant")


def _resize_binary(window: np.ndarray) -> np.ndarray:
    source = Image.fromarray(window.astype(np.uint8) * 255)
    resized = source.resize((32, 64), Image.Resampling.NEAREST)
    return np.asarray(resized, dtype=np.float32) / 255.0


def _empty_plan(data_level: str, frame_step: int, normalized_height: int) -> FramePlan:
    parameters = {
        "data_level": data_level,
        "frame_step": frame_step,
        "normalized_height": normalized_height,
        "status": "no_ink",
    }
    return FramePlan(
        frame_indices=(),
        centers=(),
        cnn_frames=np.empty((0, 1, 48, 48), dtype=np.float32),
        gmm_frames=np.empty((0, 64, 32), dtype=np.float32),
        sequence_length=0,
        preprocessing_hash=stable_fingerprint(parameters),
        status="no_ink",
        normalized_gray=np.empty((0, 0), dtype=np.float32),
        centerline=np.empty((0,), dtype=np.float32),
    )
