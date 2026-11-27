"""Variable-length sequence collation and leakage checks for SEN training."""

from __future__ import annotations

import random
from typing import Iterable, Sequence

import numpy as np
import torch

from lab3.chinese.data.manifest import Sample


class SenDataError(ValueError):
    """Raised when SEN sequences or writer manifests are malformed."""


class LengthBucketBatchSampler:
    """Shuffle examples within length-local buckets to limit sequence padding."""

    def __init__(
        self,
        lengths: Sequence[int],
        *,
        batch_size: int,
        seed: int = 42,
        bucket_multiplier: int = 20,
    ) -> None:
        self.lengths = tuple(int(length) for length in lengths)
        if not self.lengths or any(length <= 0 for length in self.lengths):
            raise SenDataError("lengths must contain positive values")
        if batch_size <= 0 or bucket_multiplier <= 0:
            raise SenDataError("batch_size and bucket_multiplier must be positive")
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.bucket_size = self.batch_size * int(bucket_multiplier)

    def batches(self, *, epoch: int = 0) -> Iterable[list[int]]:
        if epoch < 0:
            raise SenDataError("epoch must be non-negative")
        ordered = sorted(range(len(self.lengths)), key=lambda index: (self.lengths[index], index))
        buckets = [ordered[start:start + self.bucket_size] for start in range(0, len(ordered), self.bucket_size)]
        randomizer = random.Random(self.seed + epoch)
        for bucket in buckets:
            randomizer.shuffle(bucket)
        randomizer.shuffle(buckets)
        for bucket in buckets:
            for start in range(0, len(bucket), self.batch_size):
                yield bucket[start:start + self.batch_size]


def collate_sequences(
    samples: Sequence[tuple[np.ndarray | torch.Tensor, int]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pad frame sequences to the batch maximum and return lengths and writer IDs."""
    if not samples:
        raise SenDataError("cannot collate an empty SEN batch")
    sequences: list[torch.Tensor] = []
    labels: list[int] = []
    for frames, writer_id in samples:
        values = torch.as_tensor(frames, dtype=torch.float32)
        if values.ndim != 4 or tuple(values.shape[1:]) != (1, 48, 48) or not len(values):
            raise SenDataError("each SEN sequence must have non-empty shape [T,1,48,48]")
        if not bool(torch.isfinite(values).all()):
            raise SenDataError("SEN frame values must be finite")
        if isinstance(writer_id, bool) or int(writer_id) < 0:
            raise SenDataError("writer IDs must be non-negative integers")
        sequences.append(values)
        labels.append(int(writer_id))
    lengths = torch.tensor([len(values) for values in sequences], dtype=torch.long)
    maximum = int(lengths.max())
    padded = torch.zeros((len(sequences), maximum, 1, 48, 48), dtype=torch.float32)
    for index, values in enumerate(sequences):
        padded[index, :len(values)] = values
    return padded, lengths, torch.tensor(labels, dtype=torch.long)


def masked_idl_loss(
    writer_logits: torch.Tensor,
    writer_ids: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mean writer-ID cross-entropy over valid complete images."""
    if writer_logits.ndim != 2 or writer_ids.ndim != 1 or len(writer_logits) != len(writer_ids):
        raise SenDataError("writer_logits and writer_ids must have shapes [B,C] and [B]")
    if not len(writer_ids) or not writer_logits.shape[1]:
        raise SenDataError("IDL loss requires at least one image and writer class")
    mask = (
        torch.ones_like(writer_ids, dtype=torch.bool)
        if valid_mask is None else valid_mask.to(device=writer_ids.device, dtype=torch.bool)
    )
    if mask.ndim != 1 or len(mask) != len(writer_ids) or not bool(mask.any()):
        raise SenDataError("valid_mask must select at least one image")
    labels = writer_ids[mask].long()
    if bool(((labels < 0) | (labels >= writer_logits.shape[1])).any()):
        raise SenDataError("writer ID is outside the classifier output range")
    return torch.nn.functional.cross_entropy(writer_logits[mask], labels, reduction="mean")


def validate_sen_writer_split(
    train_samples: Iterable[Sample],
    dev_samples: Iterable[Sample],
) -> dict[str, int]:
    """Require disjoint sample IDs and retain every dev writer class in train."""
    train = tuple(train_samples)
    dev = tuple(dev_samples)
    train_ids = {sample.sample_id for sample in train}
    dev_ids = {sample.sample_id for sample in dev}
    overlap = train_ids & dev_ids
    if overlap:
        raise SenDataError(f"SEN train/dev sample ID overlap: {sorted(overlap)[:8]}")
    train_writers = {sample.sen_writer_id for sample in train if sample.sen_writer_id is not None}
    dev_writers = {sample.sen_writer_id for sample in dev if sample.sen_writer_id is not None}
    if any(sample.sen_writer_id is None for sample in train + dev):
        raise SenDataError("all SEN samples must have a writer class")
    missing = dev_writers - train_writers
    if missing:
        raise SenDataError(f"SEN dev writer classes are absent from train: {sorted(missing)}")
    return {
        "train_samples": len(train),
        "dev_samples": len(dev),
        "train_writer_classes": len(train_writers),
        "dev_writer_classes": len(dev_writers),
        "shared_writer_classes": len(train_writers & dev_writers),
    }
