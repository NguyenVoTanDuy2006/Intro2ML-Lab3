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


def split_overlapping_lines(
    mask: Image.Image, bodies: list[Bounds], scale_x: float, scale_y: float,
) -> tuple[list[Box], dict[Box, LineBand]] | None:
    ordered = sorted(bodies, key=lambda body: (body[1] + body[3]) / 2)
    if len(ordered) < 2 or not any(a[3] > b[1] for a, b in zip(ordered, ordered[1:])):
        return None
    centers = [(top + bottom) / 2 for _, top, _, bottom in ordered]
    gaps = [b - a for a, b in zip(centers, centers[1:])]
    typical_gap = median(gaps)
    if min(gaps) < max(3, typical_gap * 0.30):
        return None

    # Refine each OCR center against the dark body of its own row.
    counts = row_counts(mask)
    radius = max(1, round(typical_gap * 0.08))
    refined = []
    for index, center in enumerate(centers):
        before = gaps[index - 1] if index else gaps[0]
        after = gaps[index] if index < len(gaps) else gaps[-1]
        low, high = max(0, round(center - before * 0.32)), min(mask.height - 1, round(center + after * 0.32))
        refined.append(max(range(low, high + 1), key=lambda y: (
            sum(counts[max(0, y - radius):y + radius + 1]), -abs(y - center),
        )))

    top = max(0, math.floor(min(ordered[0][1], refined[0] - gaps[0])))
    bottom = min(mask.height, math.ceil(max(ordered[-1][3], refined[-1] + gaps[-1])))
    paths = [[(0, top), (mask.width, top)]]
    for first, second in zip(refined, refined[1:]):
        paths.append(seam_between(mask, first, second))
    paths.append([(0, bottom), (mask.width, bottom)])

    boxes, bands = [], {}
    width = round(mask.width * scale_x)
    pad = max(3, math.ceil(typical_gap * 0.32))
    for (left, _, right, _), upper, lower in zip(ordered, paths[:-1], paths[1:], strict=True):
        upper = [(round(x * scale_x), round(y * scale_y)) for x, y in upper]
        lower = [(round(x * scale_x), round(y * scale_y) - 1) for x, y in lower]
        box = Box(
            max(0, math.floor((left - pad) * scale_x)), min(y for _, y in upper),
            min(width, math.ceil((right + pad) * scale_x)), max(y for _, y in lower) + 1,
        )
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
