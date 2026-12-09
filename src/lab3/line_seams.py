"""Separate overlapping OCR boxes on dense, single-column handwritten pages."""

import math
from statistics import median

from PIL import Image, ImageChops, ImageFilter

from .page_layout import Box, LineBand, row_counts

Bounds = tuple[float, float, float, float]
Path = list[tuple[int, int]]


def contrast_mask(page: Image.Image) -> Image.Image:
    radius = max(3, min(page.size) / 140)
    with page.filter(ImageFilter.GaussianBlur(radius)) as paper, ImageChops.subtract(paper, page) as contrast:
        return contrast.point([255 if shade >= 16 else 0 for shade in range(256)])


def recover_row_centers(
    mask: Image.Image, bodies: list[Bounds], centers: list[int], pitch: float,
) -> tuple[list[Bounds], list[int]]:
    """Use a regular run of ink peaks when dense provider boxes drift across rows."""
    width = median(right - left for left, _, right, _ in bodies)
    recovered_boxes, recovered_centers = [], []
    start = 0
    while start < len(bodies):
        end = start + 1
        while end < len(bodies):
            left, top, right, bottom = bodies[end]
            if (min(right - left, bodies[end - 1][2] - bodies[end - 1][0]) < 0.7 * width
                    or bodies[end - 1][3] <= top
                    or (top + bottom - bodies[end - 1][1] - bodies[end - 1][3]) / 2 > 1.5 * pitch):
                break
            end += 1
        group = bodies[start:end]
        guide = centers[start:end]
        peaks = ink_row_centers(mask, group, guide, pitch) if len(group) >= 5 else []
        lower_bound = centers[start - 1] + 2 if start else -1
        upper_bound = centers[end] - 2 if end < len(bodies) else mask.height
        if peaks and lower_bound < peaks[0] <= peaks[-1] < upper_bound:
            # A recovered row can fall between two provider boxes. Use the horizontal
            # extent of its neighbors so punctuation at either end remains visible.
            for center in peaks:
                nearest = sorted(group, key=lambda box: abs((box[1] + box[3]) / 2 - center))[:2]
                recovered_boxes.append((min(b[0] for b in nearest), center - pitch / 2,
                                        max(b[2] for b in nearest), center + pitch / 2))
            recovered_centers.extend(peaks)
        else:
            recovered_boxes.extend(group)
            recovered_centers.extend(guide)
        start = end
    return recovered_boxes, recovered_centers


def ink_row_centers(mask: Image.Image, group: list[Bounds], guide: list[int], pitch: float) -> list[int]:
    left = round(median(box[0] for box in group))
    right = round(median(box[2] for box in group))
    margin = max(2, round(pitch * 0.2))
    top = max(0, guide[0] - round(pitch * 0.45) - margin)
    bottom = min(mask.height, guide[-1] + round(pitch * 0.5) + margin + 1)
    with mask.crop((left, top, right, bottom)) as column:
        counts = row_counts(column)
    profile = [sum(counts[max(0, i - margin // 2):i + margin // 2 + 1]) for i in range(len(counts))]
    floor = median(profile)
    candidates = [i for i in range(margin, len(counts) - margin)
                  if profile[i] >= floor and profile[i] > profile[i - 1] and profile[i] >= profile[i + 1]]
    peaks: list[int] = []
    for index in sorted(candidates, key=profile.__getitem__, reverse=True):
        if all(abs(index - other) >= 0.65 * pitch for other in peaks):
            peaks.append(index)
    peaks.sort()
    if abs(len(peaks) - len(guide)) > 1 or len(peaks) < 5:
        return []
    if any(not 0.65 * pitch <= b - a <= 1.4 * pitch for a, b in zip(peaks, peaks[1:])):
        return []
    # Ink density often peaks near the writing baseline. Put the seam search
    # anchors slightly above it, inside the body of each line.
    return [top + index - round(pitch * 0.15) for index in peaks]


def split_overlapping_lines(
    mask: Image.Image, bodies: list[Bounds], scale_x: float, scale_y: float, watermarks: list[Bounds],
) -> tuple[list[Box], dict[Box, LineBand]] | None:
    ordered = sorted(bodies, key=lambda body: (body[1] + body[3]) / 2)
    if len(ordered) < 2 or not any(a[3] > b[1] for a, b in zip(ordered, ordered[1:])):
        return None
    centers = [(top + bottom) / 2 for _, top, _, bottom in ordered]
    gaps = [b - a for a, b in zip(centers, centers[1:])]
    typical_gap = max(3, median(gaps))

    # Refine each OCR center against the dark body of its own row.
    radius = max(1, round(typical_gap * 0.08))
    refined = []
    for index, center in enumerate(centers):
        before = gaps[index - 1] if index else gaps[0]
        after = gaps[index] if index < len(gaps) else gaps[-1]
        left, _, right, _ = ordered[index]
        low, high = max(0, round(center - before * 0.32)), min(mask.height - 1, round(center + after * 0.32))
        low = min(low, high)
        top = max(0, low - radius)
        with mask.crop((math.floor(left), top, math.ceil(right), min(mask.height, high + radius + 1))) as strip:
            counts = row_counts(strip)
        refined.append(max(range(low, high + 1), key=lambda y: (
            sum(counts[max(0, y - top - radius):y - top + radius + 1]), -abs(y - center),
        )))

    ordered, refined = recover_row_centers(mask, ordered, refined, typical_gap)

    top = max(0, math.floor(min(ordered[0][1], refined[0] - gaps[0])))
    bottom = min(mask.height, math.ceil(max(ordered[-1][3], refined[-1] + gaps[-1])))
    paths = [[(0, top), (mask.width, top)]]
    for first, second in zip(refined, refined[1:]):
        if second - first >= 3:
            paths.append(seam_between(mask, first, second))
        else:
            boundary = min(mask.height, first + 1)
            paths.append([(0, boundary), (mask.width, boundary)])
    paths.append([(0, bottom), (mask.width, bottom)])

    boxes, bands = [], {}
    width = round(mask.width * scale_x)
    pad = max(3, math.ceil(typical_gap * 0.32))
    for (left, _, right, _), center, upper, lower in zip(ordered, refined, paths[:-1], paths[1:], strict=True):
        for wm_left, wm_top, wm_right, _ in watermarks:
            if left < wm_right and right > wm_left and center + typical_gap * 0.3 < wm_top:
                lower = [(x, min(y, math.floor(wm_top) - 1)) for x, y in lower]
        upper = [(round(x * scale_x), round(y * scale_y)) for x, y in upper]
        lower = [(round(x * scale_x), round(y * scale_y) - 1) for x, y in lower]
        box = Box(
            max(0, math.floor((left - pad) * scale_x)), min(y for _, y in upper),
            min(width, math.ceil((right + pad) * scale_x)), max(y for _, y in lower) + 1,
        )
        if box.bottom > box.top:
            boxes.append(box)
            bands[box] = LineBand(upper, lower)
    return boxes, bands


def seam_between(mask: Image.Image, first: int, second: int) -> Path:
    """Find a smooth left-to-right cut through low-ink pixels between two row cores."""
    gap = second - first
    low = first + max(1, round(gap * 0.18))
    high = max(low, second - max(1, round(gap * 0.18)))
    center = (first + second) / 2
    step = max(8, round(mask.width / 80))
    max_delta = max(2, round(step * 0.35))
    rows = range(low, high + 1)
    columns = list(range(0, mask.width, step))
    costs = {y: 0.0 for y in rows}
    moves = []
    with mask.crop((0, low - 1, mask.width, high + 2)) as strip:
        data = strip.tobytes()
    width = mask.width
    for x in columns:
        end = min(x + step, width)
        next_costs, previous = {}, {}
        for y in rows:
            offset = (y - low + 1) * width
            ink = sum(data.count(255, offset + dy * width + x, offset + dy * width + end) for dy in (-1, 0, 1))
            prior = min(range(max(low, y - max_delta), min(high, y + max_delta) + 1),
                        key=lambda prev: costs[prev] + abs(y - prev) * 0.8)
            next_costs[y] = costs[prior] + abs(y - prior) * 0.8 + ink + abs(y - center) * 0.17
            previous[y] = prior
        moves.append(previous)
        costs = next_costs
    y = min(rows, key=costs.__getitem__)
    path = [(width, y)]
    for x, previous in zip(reversed(columns), reversed(moves), strict=True):
        path.append((min(x + step // 2, width), y))
        y = previous[y]
    path.append((0, y))
    return list(reversed(path))
