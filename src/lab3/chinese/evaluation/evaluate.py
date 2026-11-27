"""Protocol-aware validation and aggregation for line-recognition predictions."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from lab3.chinese.evaluation.cer import corpus_cer


PROTOCOLS = {"casia_dev", "icdar2013_full", "writer_support_query"}


class EvaluationError(ValueError):
    """Raised when predictions violate a frozen evaluation protocol."""


def evaluate_predictions(
    records: Iterable[Mapping[str, Any]],
    *,
    protocol: str,
    expected_line_ids: Sequence[str],
    manifest_hash: str | None = None,
    checkpoint_hash: str | None = None,
    allow_test_evaluation: bool = False,
    checkpoint_locked: bool = False,
    support_line_ids: Sequence[str] = (),
) -> dict[str, Any]:
    """Validate a complete fixed line set and return corpus-level CER.

    ``icdar2013_full`` is deliberately opt-in and requires an already locked
    checkpoint. Failed decodes count as empty hypotheses so their reference
    characters remain in the denominator.
    """
    if protocol not in PROTOCOLS:
        raise EvaluationError(f"unsupported evaluation protocol: {protocol}")
    if protocol == "icdar2013_full" and not (allow_test_evaluation and checkpoint_locked):
        raise EvaluationError(
            "ICDAR evaluation requires explicit permission and a locked checkpoint"
        )
    if protocol == "writer_support_query" and not support_line_ids:
        raise EvaluationError("support/query evaluation requires support line IDs")

    expected = _unique_ids(expected_line_ids, "expected line IDs")
    supports = set(_unique_ids(support_line_ids, "support line IDs"))
    if supports.intersection(expected):
        raise EvaluationError("support and scored query line IDs overlap")

    by_id: dict[str, Mapping[str, Any]] = {}
    for record in records:
        line_id = str(record.get("line_id", record.get("sample_id", "")))
        if not line_id:
            raise EvaluationError("prediction record is missing line_id")
        if line_id in by_id:
            raise EvaluationError(f"duplicate prediction for line {line_id!r}")
        if protocol == "writer_support_query":
            if line_id in supports:
                raise EvaluationError(f"support line {line_id!r} appears in scored predictions")
            if record.get("role") != "query":
                raise EvaluationError(f"line {line_id!r} is not marked as a query line")
        by_id[line_id] = record

    actual = set(by_id)
    expected_set = set(expected)
    if actual != expected_set:
        missing = sorted(expected_set - actual)
        extra = sorted(actual - expected_set)
        raise EvaluationError(f"prediction line set mismatch; missing={missing}, extra={extra}")

    ordered_records = [by_id[line_id] for line_id in expected]
    pairs: list[tuple[str, str]] = []
    failures = 0
    for record in ordered_records:
        reference = str(record.get("reference", ""))
        prediction = str(record.get("prediction", ""))
        if record.get("status") == "failed":
            prediction = ""
            failures += 1
        pairs.append((reference, prediction))
    cer = corpus_cer(pairs)
    result = {
        "protocol": protocol,
        "line_ids": list(expected),
        "prediction_count": len(ordered_records),
        "decode_failures": failures,
        "substitutions": cer.substitutions,
        "deletions": cer.deletions,
        "insertions": cer.insertions,
        "errors": cer.errors,
        "reference_characters": cer.reference_length,
        "cer_percent": cer.percentage if ordered_records else None,
        "manifest_hash": manifest_hash,
        "checkpoint_hash": checkpoint_hash,
        "support_line_ids": sorted(supports),
    }
    return result


def compare_prediction_sets(
    model_reports: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Build a comparable table only when protocol, manifest and line set match."""
    if not model_reports:
        raise EvaluationError("at least one model report is required")
    names = sorted(model_reports)
    first = model_reports[names[0]]
    shared_protocol = first.get("protocol")
    shared_ids = _unique_ids(first.get("line_ids", ()), "report line IDs")
    shared_manifest = first.get("manifest_hash")
    if shared_protocol not in PROTOCOLS:
        raise EvaluationError(f"unsupported report protocol: {shared_protocol}")
    if not shared_manifest:
        raise EvaluationError("model report is missing manifest_hash")
    rows: list[dict[str, Any]] = []
    for name in names:
        report = model_reports[name]
        if report.get("protocol") != shared_protocol:
            raise EvaluationError("model reports use different evaluation protocols")
        if _unique_ids(report.get("line_ids", ()), "report line IDs") != shared_ids:
            raise EvaluationError("model reports use different fixed line sets")
        if report.get("manifest_hash") != shared_manifest:
            raise EvaluationError("model reports use different evaluation manifests")
        checkpoint_hash = report.get("checkpoint_hash")
        if not checkpoint_hash:
            raise EvaluationError(f"{name} report is missing checkpoint_hash")
        cer = report.get("cer_percent")
        if not isinstance(cer, (int, float)) or not math.isfinite(float(cer)):
            raise EvaluationError(f"{name} report has no finite CER")
        rows.append({
            "model": name,
            "protocol": shared_protocol,
            "line_count": len(shared_ids),
            "cer_percent": float(cer),
            "manifest_hash": shared_manifest,
            "checkpoint_hash": checkpoint_hash,
            "prediction_count": report.get("prediction_count"),
            "decode_failures": report.get("decode_failures"),
        })
    return rows


def _unique_ids(values: Sequence[str], label: str) -> tuple[str, ...]:
    try:
        result = tuple(str(value) for value in values)
    except TypeError as exc:
        raise EvaluationError(f"{label} must be a sequence") from exc
    if any(not value for value in result):
        raise EvaluationError(f"{label} cannot contain empty values")
    if len(set(result)) != len(result):
        raise EvaluationError(f"{label} contain duplicates")
    return tuple(sorted(result))
