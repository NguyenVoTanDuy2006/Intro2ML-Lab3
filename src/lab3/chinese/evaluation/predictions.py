"""Atomic line-level prediction artifacts and corpus CER summaries."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping

from lab3.chinese.evaluation.cer import corpus_cer


def write_prediction_records(
    path: str | Path,
    records: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Write prediction JSONL atomically and summarize corpus character error."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    pairs: list[tuple[str, str]] = []
    count = 0
    failures = 0
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="\n", prefix=f".{output.name}.",
            suffix=".tmp", dir=output.parent, delete=False,
        ) as destination:
            temporary = Path(destination.name)
            for record in records:
                item = dict(record)
                reference = str(item.get("reference", ""))
                prediction = str(item.get("prediction", ""))
                item["reference"] = reference
                item["prediction"] = prediction
                pairs.append((reference, prediction))
                failures += int(item.get("status") == "failed")
                destination.write(json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n")
                count += 1
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, output)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    cer = corpus_cer(pairs)
    return {
        "prediction_count": count,
        "decode_failures": failures,
        "substitutions": cer.substitutions,
        "deletions": cer.deletions,
        "insertions": cer.insertions,
        "reference_characters": cer.reference_length,
        "cer_percent": cer.percentage if count else None,
        "predictions": str(output),
    }
