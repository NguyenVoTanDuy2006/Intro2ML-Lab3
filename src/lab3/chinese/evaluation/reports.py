"""Provenance-aware comparison tables for the FAST ablation matrix."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from lab3.chinese.training.fast_matrix import FastMatrixError, FastMatrixJob, validate_fast_matrix


PAPER_FAST_CER: dict[tuple[str, int, int], float] = {
    ("M4", 0, 1): 9.10,
    ("M4", 1, 1): 9.05,
    ("M4", 2, 1): 8.97,
    ("M4", 3, 1): 8.94,
    ("M5", 0, 1): 8.86,
    ("M5", 1, 1): 8.83,
    ("M5", 2, 1): 8.80,
    ("M5", 3, 1): 8.83,
    ("M6", 0, 1): 9.22,
    ("M6", 1, 1): 8.88,
    ("M6", 2, 1): 8.73,
    ("M6", 3, 1): 8.71,
    ("M6", 3, 2): 8.51,
}


def build_fast_matrix_report(
    jobs: Sequence[FastMatrixJob],
    reports: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Build CER deltas and checkpoint/config provenance rows.

    Result mappings may be keyed by the stable job ``config_hash`` or ``run_id``.
    Missing jobs remain explicit rows with ``result_status='not_run'``.
    """
    shared = validate_fast_matrix(jobs)
    rows: list[dict[str, Any]] = []
    completed_configs = 0
    for job in jobs:
        payload = reports.get(job.config_hash, reports.get(job.run_id))
        if payload is None:
            rows.append(_result_row(job, epoch=1, dev=None, checkpoint=None, status="not_run"))
            continue
        _validate_report_for_job(job, payload)
        completed_configs += int(payload.get("status") in {"completed", "session_complete"})
        epoch_reports = payload.get("epoch_reports", [])
        if not isinstance(epoch_reports, list) or not epoch_reports:
            rows.append(_result_row(job, epoch=1, dev=None, checkpoint=None, status="no_epoch_report"))
            continue
        for epoch_payload in epoch_reports:
            if not isinstance(epoch_payload, Mapping):
                raise FastMatrixError("FAST epoch report must be an object")
            try:
                epoch = int(epoch_payload["epoch"])
            except (KeyError, TypeError, ValueError) as exc:
                raise FastMatrixError("FAST epoch report has no valid epoch number") from exc
            if epoch not in {1, 2}:
                raise FastMatrixError(f"unsupported FAST report epoch: {epoch}")
            dev = epoch_payload.get("dev")
            if dev is not None and not isinstance(dev, Mapping):
                raise FastMatrixError("FAST dev report must be an object or null")
            if isinstance(dev, Mapping):
                dev_manifest_hash = dev.get("manifest_hash")
                if dev_manifest_hash is not None and dev_manifest_hash != job.dev_manifest_hash:
                    raise FastMatrixError("FAST result uses a different development manifest")
                if dev.get("eval_protocol", job.eval_protocol) != job.eval_protocol:
                    raise FastMatrixError("FAST result uses a different evaluation protocol")
            status = str(dev.get("status", "not_evaluated")) if isinstance(dev, Mapping) else "not_evaluated"
            rows.append(_result_row(
                job,
                epoch=epoch,
                dev=dev,
                checkpoint=epoch_payload.get("checkpoint"),
                status=status,
            ))
    return {
        "stage": "fast_matrix_evaluation",
        "status": "complete" if completed_configs == len(jobs) else "incomplete",
        "expected_variant_count": len(jobs),
        "completed_config_count": completed_configs,
        "run_row_count": len(rows),
        "shared_inputs": shared,
        "paper_reference_scope": "FAST Table 5 / E13-E14; reference values are not reproduced results",
        "rows": rows,
    }


def _validate_report_for_job(job: FastMatrixJob, report: Mapping[str, Any]) -> None:
    checks = (
        ("config_hash", job.config_hash),
        ("m2_hash", job.m2_hash),
        ("m3_hash", job.m3_hash),
        ("data_hash", job.data_hash),
        ("train_manifest_hash", job.train_manifest_hash),
        ("source_code_hash", job.source_code_hash),
        ("eval_protocol", job.eval_protocol),
        ("fusion_strategy", job.fusion_strategy),
        ("tau", job.tau),
    )
    for key, expected in checks:
        if report.get(key) != expected:
            raise FastMatrixError(
                f"FAST matrix result {key} does not match immutable input/config ({expected!r})"
            )
    variant = report.get("model_variant")
    if variant is not None and variant != job.variant:
        raise FastMatrixError("FAST matrix result model variant does not match its job")


def _result_row(
    job: FastMatrixJob,
    *,
    epoch: int,
    dev: Mapping[str, Any] | None,
    checkpoint: Any,
    status: str,
) -> dict[str, Any]:
    cer_value = dev.get("cer_percent") if dev is not None else None
    cer = float(cer_value) if isinstance(cer_value, (int, float)) and math.isfinite(cer_value) else None
    paper_cer = PAPER_FAST_CER.get((job.variant, job.tau, epoch))
    delta = cer - paper_cer if cer is not None and paper_cer is not None else None
    return {
        "run_id": job.run_id,
        "variant": job.variant,
        "fusion_strategy": job.fusion_strategy,
        "tau": job.tau,
        "epoch": epoch,
        "result_status": status,
        "cer_percent": cer,
        "paper_cer_percent": paper_cer,
        "delta_from_paper_pp": delta,
        "checkpoint": None if checkpoint is None else str(checkpoint),
        "config_hash": job.config_hash,
        "m2_hash": job.m2_hash,
        "m3_hash": job.m3_hash,
        "train_manifest_hash": job.train_manifest_hash,
        "dev_manifest_hash": job.dev_manifest_hash,
        "eval_protocol": job.eval_protocol,
        "data_hash": job.data_hash,
        "source_code_hash": job.source_code_hash,
        "prediction_count": None if dev is None else dev.get("prediction_count"),
        "decode_failures": None if dev is None else dev.get("decode_failures"),
    }
