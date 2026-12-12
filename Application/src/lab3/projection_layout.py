"""Find a single column of handwriting using dark-pixel counts by row."""

from statistics import median

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .page_layout import Box, DETECTION_SIZE, PageLayout, align_mask, orient_page, rectangular_box


def row_peaks(profile: NDArray[np.float64], width: int) -> list[int]:
    distance = max(4, round(width / 36))
    minimum_prominence = max(3, width * 0.027, float(profile.max()) * 0.12)
    maxima = np.flatnonzero((profile[1:-1] >= profile[:-2]) & (profile[1:-1] > profile[2:])) + 1
    peaks: list[int] = []
    for row in sorted(maxima.tolist(), key=profile.__getitem__, reverse=True):
        if any(abs(row - accepted) < distance for accepted in peaks):
            continue
        left = profile[max(0, row - distance):row]
        right = profile[row + 1:row + distance + 1]
        if profile[row] - max(float(left.min()), float(right.min())) >= minimum_prominence:
            peaks.append(row)
    return sorted(peaks)


def detect_projection_lines(image: Image.Image) -> PageLayout:
    upright, orientation = orient_page(image)
    scale = min(1.0, DETECTION_SIZE / max(upright.size))
    size = tuple(max(1, round(length * scale)) for length in upright.size)
    sx, sy = upright.width / size[0], upright.height / size[1]
    margin = size[0] // 100
    with upright.resize(size, Image.Resampling.LANCZOS) as preview:
        pixels = np.asarray(preview)
        interior = pixels[:, margin:size[0] - margin]
        ink, paper = np.percentile(interior, [5, 75])
        threshold = paper - np.clip((paper - ink) * 0.65, 25, 90)
        mask_pixels = np.where(pixels < threshold, 255, 0).astype(np.uint8)
    if margin:
        mask_pixels[:, :margin] = 0
        mask_pixels[:, -margin:] = 0
    with Image.fromarray(mask_pixels) as mask:
        aligned, rows, slope, offset = align_mask(mask)
        height = aligned.height
        if aligned is not mask:
            aligned.close()
    if height < 3:
        return PageLayout(upright, orientation, 0, 0, [])
    profile = np.convolve(rows, [1 / 16, 4 / 16, 6 / 16, 4 / 16, 1 / 16], mode="full")[2:height + 2]
    peaks = row_peaks(profile, size[0])
    if not peaks:
        return PageLayout(upright, orientation, 0, 0, [])

    spacing = median(b - a for a, b in zip(peaks, peaks[1:])) if len(peaks) > 1 else max(10, size[0] / 18)
    edges = [max(0, round(peaks[0] - spacing * 0.85))]
    for upper, lower in zip(peaks, peaks[1:]):
        start = upper + round((lower - upper) * 0.18)
        end = lower - round((lower - upper) * 0.26)
        edges.append(start + int(np.argmin(profile[start:end + 1])))
    edges.append(min(height, round(peaks[-1] + spacing * 0.65)))
    bounds = (upright.width, round(height * sy))
    left, right = margin * sx, (size[0] - margin) * sx
    boxes: list[Box] = []
    for top, bottom in zip(edges, edges[1:]):
        box = rectangular_box((left, top * sy, right, bottom * sy), bounds)
        if box is not None:
            boxes.append(box)
    return PageLayout(upright, orientation, slope * sy / sx, offset * sy, boxes)
