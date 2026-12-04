"""Writer-ID classification metrics for SEN validation and checkpoint selection."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True, slots=True)
class WriterMetrics:
    correct: int
    total: int
    top1_accuracy: float


def writer_metrics(logits: torch.Tensor, writer_ids: torch.Tensor) -> WriterMetrics:
    """Return top-1 writer accuracy over complete images."""
    if logits.ndim != 2 or writer_ids.ndim != 1 or len(logits) != len(writer_ids):
        raise ValueError("logits and writer_ids must have shapes [B,C] and [B]")
    if not len(writer_ids) or not logits.shape[1]:
        raise ValueError("writer metrics require at least one image and writer class")
    predictions = logits.argmax(dim=1)
    correct = int((predictions == writer_ids).sum().item())
    total = int(len(writer_ids))
    return WriterMetrics(correct, total, correct / total)
