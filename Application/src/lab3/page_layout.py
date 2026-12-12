"""Find handwriting lines in a single column using Pillow row projections."""

import math
from io import BytesIO
from itertools import groupby
from typing import NamedTuple

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

DETECTION_SIZE = 1200


class Box(NamedTuple):
    left: int
    top: int
    right: int
    bottom: int


class PageLayout(NamedTuple):
    image: Image.Image
    orientation: int
    slope: float
    offset: float
    lines: list[Box]
    polygons: list[list[tuple[int, int]]] | None = None

    def crop_line(self, index: int) -> Image.Image:
        box = self.lines[index]
        crop = self.crop(box)
        if self.polygons is None:
            return crop
        points = [(x - box.left, y - box.top) for x, y in self.polygons[index]]
        with crop, Image.new("L", crop.size) as mask, Image.new(crop.mode, crop.size, 255) as paper:
            ImageDraw.Draw(mask).polygon(points, fill=255)
            return Image.composite(crop, paper, mask)

    def crop(self, box: Box) -> Image.Image:
        if self.slope:
            # Map the deskewed crop straight into the full-resolution source.
            return self.image.transform(
                (box.right - box.left, box.bottom - box.top),
                Image.Transform.AFFINE,
                (1, 0, box.left, self.slope, 1, box.top + self.slope * box.left + self.offset),
                resample=Image.Resampling.BICUBIC,
                fillcolor=255,
            )
        return self.image.crop(box)

    def source_box(self, box: Box) -> Box:
        width, height = self.image.size
        shifts = [self.slope * x + self.offset for x in (box.left, box.right)]
        left, right = box.left, box.right
        top = max(0, math.floor(box.top + min(shifts)))
        bottom = min(height, math.ceil(box.bottom + max(shifts)))
        # Undo the JPEG EXIF transform to report bounds in the stored raster.
        match self.orientation:
            case 2:
                return Box(width - right, top, width - left, bottom)
            case 3:
                return Box(width - right, height - bottom, width - left, height - top)
            case 4:
                return Box(left, height - bottom, right, height - top)
            case 5:
                return Box(top, left, bottom, right)
            case 6:
                return Box(top, width - right, bottom, width - left)
            case 7:
                return Box(height - bottom, width - right, height - top, width - left)
            case 8:
                return Box(height - bottom, left, height - top, right)
        return Box(left, top, right, bottom)


def jpeg_preview(
    page: Image.Image, *, max_bytes: int, max_side: int, min_side: int,
) -> tuple[bytes, tuple[int, int]] | None:
    scale = min(1.0, max_side / max(page.size))
    while True:
        size = (max(1, round(page.width * scale)), max(1, round(page.height * scale)))
        if min(size) < min_side:
            return None
        with page.resize(size, Image.Resampling.LANCZOS, reducing_gap=2.0) as preview, BytesIO() as output:
            preview.save(output, "JPEG", quality=90)
            if output.tell() < max_bytes:
                return output.getvalue(), size
        scale *= 0.75


def rectangular_box(bounds: tuple[float, float, float, float], size: tuple[int, int]) -> Box | None:
    width, height = size
    left, top, right, bottom = bounds
    left, top = max(0, left), max(0, top)
    right, bottom = min(width, right), min(height, bottom)
    if left >= right or top >= bottom:
        return None
    return Box(math.floor(left), math.floor(top), math.ceil(right), math.ceil(bottom))


def line_contrast(image: Image.Image) -> Image.Image:
    radius = max(3, min(image.size) / 140)
    with image.filter(ImageFilter.GaussianBlur(radius)) as paper, ImageChops.subtract(paper, image) as dark:
        return dark.point([255 if shade >= 16 else 0 for shade in range(256)])


def separate_line_boxes(mask: Image.Image, boxes: list[Box]) -> list[Box]:
    """Use one horizontal cut per overlapping pair in reading order."""
    separated = list(boxes)
    for index, (upper, lower) in enumerate(zip(boxes, boxes[1:])):
        left, right = max(upper.left, lower.left), min(upper.right, lower.right)
        upper_center = (upper.top + upper.bottom) / 2
        lower_center = (lower.top + lower.bottom) / 2
        gap = lower_center - upper_center
        if (upper.bottom <= lower.top or gap < 3
                or right - left < max(1, min(upper.right - upper.left, lower.right - lower.left) / 2)):
            continue
        middle = (upper_center + lower_center) / 2
        start = max(lower.top, upper.top + 1, math.ceil(upper_center + gap * 0.2))
        end = min(upper.bottom, lower.bottom - 1, math.floor(lower_center - gap * 0.2))
        if start > end:
            continue
        with mask.crop((left, start - 1, right, end + 1)) as strip:
            counts = row_counts(strip)
        cut = min(range(start, end + 1), key=lambda y: (
            counts[y - start] + counts[y - start + 1]
            + (right - left) * 0.12 * abs(y - middle) / gap,
            abs(y - middle),
        ))
        previous = separated[index]
        separated[index] = Box(previous.left, previous.top, previous.right, cut)
        separated[index + 1] = Box(lower.left, cut, lower.right, lower.bottom)
    return separated


def ink_mask(image: Image.Image) -> Image.Image:
    # The bright side of the histogram estimates the paper color locally on this page.
    remaining = image.width * image.height // 5 + 1
    background = 255
    for shade, count in reversed(list(enumerate(image.histogram()))):
        remaining -= count
        if remaining <= 0:
            background = shade
            break
    return image.point([255 if shade <= background - 25 else 0 for shade in range(256)])


def row_counts(mask: Image.Image) -> list[int]:
    data = mask.tobytes()
    return [data.count(255, start, start + mask.width) for start in range(0, len(data), mask.width)]


def align_mask(mask: Image.Image) -> tuple[Image.Image, list[int], float, float]:
    # Projection energy increases when ink from the same line lands on the same rows.
    width, height = mask.size
    rows = row_counts(mask)
    best = mask, rows, 0.0, 0.0
    best_score = sum(count * count for count in rows) * 1.04
    padding = math.ceil(math.tan(math.radians(6)) * width / 2) + 1
    for half_degree in range(-12, 13):
        if half_degree == 0:
            continue
        slope = math.tan(math.radians(half_degree / 2))
        offset = -padding - slope * width / 2
        aligned = mask.transform(
            (width, height + 2 * padding), Image.Transform.AFFINE, (1, 0, 0, slope, 1, offset)
        )
        rows = row_counts(aligned)
        score = sum(count * count for count in rows)
        if score > best_score:
            best = aligned, rows, slope, offset
            best_score = score
    return best


def line_boxes(mask: Image.Image, rows: list[int]) -> list[Box]:
    threshold = max(2, round(min(max(rows) * 0.12, mask.width * 0.02)))
    bands: list[tuple[int, int]] = []
    for occupied, group in groupby(enumerate(rows), key=lambda row: row[1] >= threshold):
        if not occupied:
            continue
        indexes = [index for index, _ in group]
        start, end = indexes[0], indexes[-1] + 1
        if bands:
            previous_start, previous_end = bands[-1]
            smaller, larger = sorted((previous_end - previous_start, end - start))
            gap = start - previous_end
            # An isolated band of descenders can have enough ink to pass the row threshold.
            if gap <= 1 or (gap <= larger * 0.25 and smaller <= larger * 0.4):
                bands[-1] = previous_start, end
                continue
        bands.append((start, end))

    bodies = [
        (start, end) for start, end in bands
        if end - start >= 2 and sum(rows[start:end]) >= max(8, round(mask.width * 0.02))
        and (bounds := mask.crop((0, start, mask.width, end)).getbbox()) is not None
        and bounds[2] - bounds[0] >= max(5, round(mask.width * 0.008))
    ]
    boxes = []
    for index, (start, end) in enumerate(bodies):
        padding = max(3, math.ceil((end - start) * 0.45))
        # Include detached dots and descenders, stopping halfway to the neighboring body.
        before = (bodies[index - 1][1] + start) // 2 if index else 0
        after = (end + bodies[index + 1][0]) // 2 if index + 1 < len(bodies) else mask.height
        top, bottom = max(before, start - padding), min(after, end + padding)
        bounds = mask.crop((0, top, mask.width, bottom)).getbbox()
        if bounds:
            boxes.append(Box(max(0, bounds[0] - padding), top, min(mask.width, bounds[2] + padding), bottom))
    return boxes


def orient_page(image: Image.Image) -> tuple[Image.Image, int]:
    orientation = image.getexif().get(274, 1)
    upright = ImageOps.exif_transpose(image) if orientation in range(2, 9) else image
    return upright, orientation


def detect_lines(image: Image.Image) -> PageLayout:
    upright, orientation = orient_page(image)
    scale = max(upright.size) / DETECTION_SIZE
    if scale > 1:
        size = (max(1, round(upright.width / scale)), max(1, round(upright.height / scale)))
        with upright.resize(size, Image.Resampling.LANCZOS, reducing_gap=2.0) as preview:
            scale_x, scale_y = upright.width / preview.width, upright.height / preview.height
            mask = ink_mask(preview)
    else:
        scale_x = scale_y = 1.0
        mask = ink_mask(upright)

    if not mask.getbbox():
        return PageLayout(upright, orientation, 0, 0, [])

    aligned, rows, slope, offset = align_mask(mask)
    max_bottom = math.ceil(aligned.height * scale_y) if slope else upright.height
    lines = [
        Box(
            math.floor(left * scale_x), math.floor(top * scale_y),
            min(upright.width, math.ceil(right * scale_x)),
            min(max_bottom, math.ceil(bottom * scale_y)),
        )
        for left, top, right, bottom in line_boxes(aligned, rows)
    ]
    return PageLayout(upright, orientation, slope * scale_y / scale_x, offset * scale_y, lines)
