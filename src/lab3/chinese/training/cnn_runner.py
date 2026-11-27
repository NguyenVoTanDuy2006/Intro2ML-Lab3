"""Frame-wise CNN–PHMM optimization, scheduling, and resumable checkpoints."""

from __future__ import annotations

import os
import random
import tempfile
import hashlib
import json
import platform
import resource
import shutil
import time
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import torch
from torch import nn

from lab3.chinese.artifacts import load_json_artifact, stable_fingerprint, write_json_artifact
from lab3.chinese.data.manifest import Sample, StageManifest, Vocabulary
from lab3.chinese.data.readers import FrameReader
from lab3.chinese.evaluation.predictions import write_prediction_records
from lab3.chinese.hmm.decoder import cnn_logits_to_decoder_scores, decode_free
from lab3.chinese.hmm.em import load_em_checkpoint
from lab3.chinese.models.cnn_phmm import CNNPHMM


class CNNTrainingError(ValueError):
    """Raised when CNN training data or checkpoint provenance is invalid."""


class CNNStageRunner:
    """Train M2 from M1 alignments and decode the fixed OCR development split."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        samples: Iterable[Sample],
        vocabulary: Vocabulary,
        stage_manifests: Mapping[str, StageManifest],
        frame_reader: FrameReader,
        artifact_root: str | Path | None = None,
    ) -> None:
        self.config = dict(config)
        self.samples = {sample.sample_id: sample for sample in samples}
        self.vocabulary = vocabulary
        self.stage_manifests = dict(stage_manifests)
        self.frame_reader = frame_reader
        root = artifact_root or self.config.get("artifact_root", "artifacts/chinese")
        self.artifact_root = Path(root).expanduser().resolve()
        self.run_root = self.artifact_root / str(self.config.get("mode", "unknown"))
        m1_root = self.config.get("m1_artifact_root", self.artifact_root)
        m1_mode = self.config.get("m1_artifact_mode", self.config.get("mode", "unknown"))
        self.m1_root = Path(m1_root).expanduser().resolve() / str(m1_mode)
        self.cnn_config = dict(self.config.get("cnn", {}))
        self.budget = dict(self.config.get("budget", {}))
        self._alignment_labels: dict[str, np.ndarray] | None = None
        self._state_map: np.ndarray | None = None
        self._state_log_priors: np.ndarray | None = None
        self._transition_parameters: np.ndarray | None = None
        self._state_count: int | None = None
        self._alignment_hash: str | None = None
        self._selected_sample_ids: tuple[str, ...] = ()

    def run(self, stage: str | None = None) -> dict[str, Any]:
        """Run ``train``, ``dev_decode``, or the ordered ``all`` pipeline."""
        selected = (stage or str(self.config.get("stage", "all"))).strip().lower()
        if selected == "train":
            return {"train": self.train()}
        if selected == "dev_decode":
            return {"dev_decode": self.dev_decode()}
        if selected == "all":
            train_report = self.train()
            if train_report["status"] != "completed":
                return {"train": train_report, "status": "interrupted"}
            return {"train": train_report, "dev_decode": self.dev_decode()}
        raise CNNTrainingError(f"Unsupported CNN stage {selected!r}")

    def train(self) -> dict[str, Any]:
        """Fit M2 from the aligned subset, checkpointing at each epoch boundary."""
        started = time.monotonic()
        self._load_m1_artifacts()
        selected = self._select_training_ids()
        if not selected:
            raise CNNTrainingError("No M1-aligned training samples are available to M2")
        data_hash = stable_fingerprint({
            "manifest_hash": self._required_manifest("m1_train", "train").manifest_hash,
            "sample_ids": selected,
            "alignment_hash": self._alignment_hash,
            "state_map_hash": _array_sha256(self._state_map),
            "state_count": self._state_count,
        })
        config_hash = stable_fingerprint({
            "architecture": "cnn_phmm_v1",
            "num_states": self._state_count,
            "cnn": self.cnn_config,
            "seed": int(self.config.get("seed", 42)),
            "training_manifest_hash": self._required_manifest("m1_train", "train").manifest_hash,
        })
        checkpoint_path = self.run_root / "cnn" / "m2_checkpoint.pt"
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        resume_mode = str(self.config.get("resume", "off"))
        if checkpoint_path.exists() and resume_mode == "off":
            raise CNNTrainingError(
                f"M2 checkpoint already exists at {checkpoint_path}; enable resume or use another artifact root"
            )
        seed = int(self.config.get("seed", 42))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        device = str(self.config.get("device", "cpu"))
        model = CNNPHMM(num_states=int(self._state_count))
        trainer = FrameBatchTrainer(
            model,
            device=device,
            learning_rate=float(self.cnn_config.get("learning_rate", 0.01)),
            momentum=float(self.cnn_config.get("momentum", 0.9)),
            weight_decay=float(self.cnn_config.get("weight_decay", 0.0001)),
            logical_batch_frames=int(self.cnn_config.get("logical_batch_frames", 1_000)),
            physical_batch_frames=int(self.cnn_config.get("physical_batch_frames", 32)),
            lr_decay_factor=float(self.cnn_config.get("lr_decay_factor", 0.92)),
            lr_decay_interval=int(self.cnn_config.get("lr_decay_interval", 4_000)),
            data_hash=data_hash,
            config_hash=config_hash,
            provenance=_runtime_provenance(device, self._alignment_hash),
        )
        if checkpoint_path.exists() and resume_mode != "off":
            selected_checkpoint = Path(resume_mode) if resume_mode not in {"auto", "off"} else checkpoint_path
            trainer.load_checkpoint(selected_checkpoint)

        max_epochs = int(self.cnn_config.get("max_epochs", 3))
        max_train_frames = int(self.cnn_config.get("max_train_frames", -1))
        if max_epochs <= 0 or max_train_frames < -1:
            raise CNNTrainingError("CNN max_epochs and max_train_frames are invalid")
        if max_train_frames == -1 and self.config.get("mode") != "train":
            raise CNNTrainingError("Uncapped M2 frame budget is allowed only in train mode")
        if trainer.epoch > max_epochs:
            raise CNNTrainingError("M2 checkpoint epoch is beyond the configured epoch limit")

        epoch_reports: list[dict[str, Any]] = []
        failures: dict[str, str] = {}
        while trainer.epoch < max_epochs:
            epoch = trainer.epoch + 1
            epoch_report = trainer.train_epoch(
                self._training_sequences(
                    epoch=epoch,
                    selected_ids=selected,
                    max_frames=max_train_frames,
                    failures=failures,
                )
            )
            if not epoch_report["valid_frames"]:
                raise CNNTrainingError("M2 epoch read no valid aligned frames")
            trainer.save_checkpoint(checkpoint_path)
            epoch_reports.append(epoch_report)

        report = {
            "stage": "m2_cnn_phmm",
            "status": "completed",
            "manifest_hash": self._required_manifest("m1_train", "train").manifest_hash,
            "alignment_hash": self._alignment_hash,
            "data_hash": data_hash,
            "config_hash": config_hash,
            "selected_samples": len(selected),
            "failed_samples": len(failures),
            "failures": failures,
            "num_states": self._state_count,
            "epochs_completed": trainer.epoch,
            "valid_frames_seen": trainer.valid_frames_seen,
            "singleton_bn_fallbacks": trainer.singleton_bn_fallbacks,
            "optimizer_steps": trainer.scheduler.optimizer_steps,
            "lr_decay_count": trainer.scheduler.decay_count,
            "epoch_reports": epoch_reports,
            "checkpoint": str(checkpoint_path),
            "resume_granularity": "epoch_boundary",
            "provenance": trainer.provenance,
            "resources": _resource_snapshot(self.artifact_root, device),
            "elapsed_seconds": time.monotonic() - started,
        }
        write_json_artifact(self.run_root / "cnn" / "m2_report.json", report)
        return report

    def dev_decode(self) -> dict[str, Any]:
        """Decode OCR-dev lines with CNN posterior correction and the M1 PHMM."""
        started = time.monotonic()
        self._load_m1_artifacts()
        checkpoint_path = self.run_root / "cnn" / "m2_checkpoint.pt"
        if not checkpoint_path.is_file():
            raise CNNTrainingError(f"M2 checkpoint is missing: {checkpoint_path}")
        train_hash = stable_fingerprint({
            "manifest_hash": self._required_manifest("m1_train", "train").manifest_hash,
            "sample_ids": self._select_training_ids(),
            "alignment_hash": self._alignment_hash,
            "state_map_hash": _array_sha256(self._state_map),
            "state_count": self._state_count,
        })
        config_hash = stable_fingerprint({
            "architecture": "cnn_phmm_v1",
            "num_states": self._state_count,
            "cnn": self.cnn_config,
            "seed": int(self.config.get("seed", 42)),
            "training_manifest_hash": self._required_manifest("m1_train", "train").manifest_hash,
        })
        device = str(self.config.get("device", "cpu"))
        model = CNNPHMM(num_states=int(self._state_count))
        trainer = FrameBatchTrainer(
            model,
            device=device,
            learning_rate=float(self.cnn_config.get("learning_rate", 0.01)),
            momentum=float(self.cnn_config.get("momentum", 0.9)),
            weight_decay=float(self.cnn_config.get("weight_decay", 0.0001)),
            logical_batch_frames=int(self.cnn_config.get("logical_batch_frames", 1_000)),
            physical_batch_frames=int(self.cnn_config.get("physical_batch_frames", 32)),
            lr_decay_factor=float(self.cnn_config.get("lr_decay_factor", 0.92)),
            lr_decay_interval=int(self.cnn_config.get("lr_decay_interval", 4_000)),
            data_hash=train_hash,
            config_hash=config_hash,
            provenance=_runtime_provenance(device, self._alignment_hash),
        )
        trainer.load_checkpoint(checkpoint_path)
        model.eval()
        manifest = self._required_manifest("ocr_dev", "dev")
        records: list[dict[str, Any]] = []
        failures: dict[str, str] = {}
        eval_batch = int(self.cnn_config.get("eval_batch_frames", 64))
        with torch.inference_mode():
            for sample_id in manifest.sample_ids:
                sample = self.samples[sample_id]
                try:
                    frame_plan = self.frame_reader.read_frames(sample_id)
                    logits = _predict_logits(model, frame_plan.cnn_frames, device, eval_batch)
                    scores = cnn_logits_to_decoder_scores(
                        logits, state_log_priors=self._state_log_priors
                    )
                    decoded = decode_free(
                        scores,
                        self.vocabulary.classes,
                        state_map=self._state_map,
                        transition_parameters=self._transition_parameters,
                    )
                    records.append({
                        "sample_id": sample_id,
                        "reference": sample.transcription,
                        "prediction": decoded.text,
                        "status": "decoded",
                        "frame_count": int(frame_plan.sequence_length),
                    })
                except Exception as exc:
                    failures[sample_id] = f"{type(exc).__name__}: {exc}"
                    records.append({
                        "sample_id": sample_id,
                        "reference": sample.transcription,
                        "prediction": "",
                        "status": "failed",
                        "frame_count": 0,
                        "failure": failures[sample_id],
                    })
        report = {
            "stage": "m2_dev_decode",
            "status": "completed" if records else "empty_dev_manifest",
            "eval_protocol": str(self.config.get("eval_protocol", "casia_dev")),
            "manifest_hash": manifest.manifest_hash,
            "decode_failures": len(failures),
            "failures": failures,
            "resources": _resource_snapshot(self.artifact_root, device),
            **write_prediction_records(self.run_root / "cnn" / "dev_predictions.jsonl", records),
            "elapsed_seconds": time.monotonic() - started,
        }
        write_json_artifact(self.run_root / "cnn" / "m2_dev_report.json", report)
        return report

    def _load_m1_artifacts(self) -> None:
        if self._alignment_labels is not None:
            return
        train_manifest = self._required_manifest("m1_train", "train")
        align_dir = self.m1_root / "align"
        m1_dir = self.m1_root / "m1"
        report_path = align_dir / "alignment_report.json"
        alignment_report = load_json_artifact(report_path)["payload"]
        if alignment_report.get("status") != "completed":
            raise CNNTrainingError("M1 alignment report is not complete")
        if alignment_report.get("manifest_hash") != train_manifest.manifest_hash:
            raise CNNTrainingError("M1 alignment report belongs to a different training manifest")
        self._alignment_hash = str(alignment_report.get("manifest_hash", ""))
        manifest_path = align_dir / "alignment_manifest.jsonl"
        if not manifest_path.is_file():
            raise CNNTrainingError(f"M1 alignment manifest is missing: {manifest_path}")
        with manifest_path.open(encoding="utf-8") as stream:
            alignment_rows = [json.loads(line) for line in stream if line.strip()]
        row_ids = {str(row["sample_id"]) for row in alignment_rows}
        if row_ids - set(train_manifest.sample_ids):
            raise CNNTrainingError("M1 alignment manifest contains samples outside m1_train")

        labels_by_sample: dict[str, np.ndarray] = {}
        shard_dir = align_dir / "shards"
        shard_hashes: list[tuple[str, str]] = []
        for shard_path in sorted(shard_dir.glob("alignment_*.npz")):
            shard_hashes.append((shard_path.name, _sha256_file(shard_path)))
            try:
                with np.load(shard_path, allow_pickle=False) as archive:
                    sample_ids = archive["sample_ids"].astype(str)
                    offsets = np.asarray(archive["offsets"], dtype=np.int64)
                    packed_labels = np.asarray(archive["labels"], dtype=np.int32)
                    statuses = archive["statuses"].astype(str)
            except (OSError, ValueError, KeyError) as exc:
                raise CNNTrainingError(f"Cannot read alignment shard {shard_path}: {exc}") from exc
            if len(offsets) != len(sample_ids) + 1 or offsets[0] != 0 or offsets[-1] != len(packed_labels):
                raise CNNTrainingError(f"Malformed offsets in alignment shard {shard_path}")
            for index, sample_id in enumerate(sample_ids):
                if statuses[index] == "aligned":
                    if sample_id in labels_by_sample:
                        raise CNNTrainingError(f"Duplicate alignment for sample {sample_id}")
                    labels_by_sample[str(sample_id)] = packed_labels[offsets[index]:offsets[index + 1]].copy()
        aligned_manifest_ids = {
            str(row["sample_id"]) for row in alignment_rows if row.get("status") == "aligned"
        }
        if set(labels_by_sample) != aligned_manifest_ids:
            raise CNNTrainingError("M1 shard labels do not match aligned manifest entries")
        rows_by_id = {str(row["sample_id"]): row for row in alignment_rows}
        for sample_id, labels in labels_by_sample.items():
            expected_frames = int(rows_by_id[sample_id].get("frames", -1))
            if expected_frames != len(labels):
                raise CNNTrainingError(f"M1 alignment frame count mismatch for {sample_id}")
        self._alignment_labels = labels_by_sample

        state_map_path = m1_dir / "state_map.npz"
        try:
            with np.load(state_map_path, allow_pickle=False) as archive:
                state_map = np.asarray(archive["state_map"], dtype=np.int64)
                metadata = json.loads(archive["metadata"].tobytes().decode("utf-8"))
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise CNNTrainingError(f"Cannot load M1 state map: {exc}") from exc
        if metadata.get("state_map_hash") != _array_sha256(state_map):
            raise CNNTrainingError("M1 state-map checksum mismatch")
        expected_emissions = len(self.vocabulary.classes) * 5 + 20
        if len(state_map) < expected_emissions:
            raise CNNTrainingError("M1 state map does not cover the configured vocabulary")
        self._state_map = state_map

        try:
            with np.load(align_dir / "state_priors.npz", allow_pickle=False) as archive:
                occupancy = np.asarray(archive["occupancy"], dtype=np.int64)
                log_priors = np.asarray(archive["log_priors"], dtype=np.float64)
        except (OSError, ValueError, KeyError) as exc:
            raise CNNTrainingError(f"Cannot load M1 state priors: {exc}") from exc
        if occupancy.ndim != 1 or log_priors.shape != occupancy.shape or not np.isfinite(log_priors).all():
            raise CNNTrainingError("M1 state priors are malformed")
        if np.any(state_map[:expected_emissions] < 0) or np.any(state_map[:expected_emissions] >= len(occupancy)):
            raise CNNTrainingError("M1 state map points outside the tied-state prior table")
        self._state_count = len(occupancy)
        self._state_log_priors = log_priors

        try:
            m1_report = load_json_artifact(m1_dir / "m1_report.json")["payload"]
            m1_checkpoint = load_em_checkpoint(
                m1_dir / "m1_checkpoint.npz",
                expected_data_hash=str(m1_report["manifest_hash"]),
                expected_config_hash=str(m1_report["config_hash"]),
            )
        except (OSError, KeyError, ValueError) as exc:
            raise CNNTrainingError(f"Cannot validate M1 checkpoint for decoding: {exc}") from exc
        transitions = m1_checkpoint.transition_parameters
        if transitions is None or transitions.ndim != 2 or transitions.shape[1] != 3:
            raise CNNTrainingError("M1 PHMM transition parameters are missing or malformed")
        self._transition_parameters = transitions
        self._alignment_hash = stable_fingerprint({
            "alignment_report_hash": _sha256_file(report_path),
            "alignment_manifest_hash": _sha256_file(manifest_path),
            "state_map_hash": _array_sha256(state_map),
            "state_priors_hash": _sha256_file(align_dir / "state_priors.npz"),
            "alignment_shards": shard_hashes,
            "m1_data_hash": m1_report["manifest_hash"],
            "m1_config_hash": m1_report["config_hash"],
        })

    def _required_manifest(self, key: str, role: str) -> StageManifest:
        try:
            manifest = self.stage_manifests[key]
        except KeyError as exc:
            raise CNNTrainingError(f"Required manifest {key!r} is missing") from exc
        if manifest.split_role != role:
            raise CNNTrainingError(f"Manifest {key!r} must have split_role={role!r}")
        unknown = set(manifest.sample_ids) - set(self.samples)
        if unknown:
            raise CNNTrainingError(f"Manifest {key!r} references unknown sample IDs")
        if role == "train" and "icdar" in key.lower():
            raise CNNTrainingError("ICDAR data cannot enter M2 training")
        return manifest

    def _select_training_ids(self) -> tuple[str, ...]:
        manifest = self._required_manifest("m1_train", "train")
        maximum = int(self.budget.get("max_samples", -1))
        selected = [sample_id for sample_id in manifest.sample_ids if sample_id in (self._alignment_labels or {})]
        if maximum >= 0:
            selected = selected[:maximum]
        self._selected_sample_ids = tuple(selected)
        return self._selected_sample_ids

    def _training_sequences(
        self,
        *,
        epoch: int,
        selected_ids: tuple[str, ...],
        max_frames: int,
        failures: dict[str, str],
    ) -> Iterable[tuple[np.ndarray, np.ndarray]]:
        assert self._alignment_labels is not None
        remaining = max_frames
        randomizer = random.Random(int(self.config.get("seed", 42)) + epoch)
        ids = list(selected_ids)
        randomizer.shuffle(ids)
        for sample_id in ids:
            if remaining == 0:
                break
            try:
                plan = self.frame_reader.read_frames(sample_id)
                labels = self._alignment_labels[sample_id]
                if len(labels) != plan.sequence_length:
                    raise CNNTrainingError(
                        f"alignment/frame count mismatch ({len(labels)} vs {plan.sequence_length})"
                    )
                if np.any((labels < 0) | (labels >= int(self._state_count))):
                    raise CNNTrainingError("alignment contains a state outside the M2 output range")
                if remaining > 0:
                    keep = min(len(labels), remaining)
                    labels = labels[:keep]
                    frames = plan.cnn_frames[:keep]
                    remaining -= keep
                else:
                    frames = plan.cnn_frames
                yield frames, labels
            except Exception as exc:
                failures[sample_id] = f"{type(exc).__name__}: {exc}"


def _predict_logits(
    model: nn.Module,
    frames: np.ndarray,
    device: str | torch.device,
    batch_size: int,
) -> np.ndarray:
    if batch_size <= 0:
        raise CNNTrainingError("eval_batch_frames must be positive")
    outputs: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(frames), batch_size):
            batch = torch.as_tensor(frames[start:start + batch_size], dtype=torch.float32, device=device)
            outputs.append(model(batch).detach().cpu().numpy())
    if not outputs:
        raise CNNTrainingError("cannot decode an empty frame sequence")
    return np.concatenate(outputs, axis=0)


def _array_sha256(array: np.ndarray | None) -> str:
    if array is None:
        return ""
    values = np.ascontiguousarray(array)
    digest = hashlib.sha256()
    digest.update(values.dtype.str.encode("ascii"))
    digest.update(np.asarray(values.shape, dtype=np.int64).tobytes())
    digest.update(memoryview(values).cast("B"))
    return digest.hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _runtime_provenance(device: str | torch.device, alignment_hash: str | None) -> dict[str, Any]:
    package_dir = Path(__file__).resolve().parent.parent
    return {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "device": str(device),
        "alignment_artifact_hash": alignment_hash,
        "implementation_hash": stable_fingerprint({
            "cnn_runner": _sha256_file(Path(__file__).resolve()),
            "cnn_model": _sha256_file(package_dir / "models" / "cnn_phmm.py"),
            "shared_decoder": _sha256_file(package_dir / "hmm" / "decoder.py"),
        }),
    }


def _resource_snapshot(root: Path, device: str | torch.device) -> dict[str, Any]:
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    peak_bytes = peak if platform.system() == "Darwin" else peak * 1024
    disk = shutil.disk_usage(root if root.exists() else root.parent)
    result: dict[str, Any] = {
        "peak_rss_bytes": peak_bytes,
        "free_disk_bytes": disk.free,
        "device": str(device),
    }
    target = torch.device(device)
    if target.type == "cuda" and torch.cuda.is_available():
        result["peak_vram_bytes"] = int(torch.cuda.max_memory_allocated(target))
        result["vram_reserved_bytes"] = int(torch.cuda.max_memory_reserved(target))
    return result


def masked_frame_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute mean state CE over valid frames only."""
    if logits.ndim != 2 or targets.ndim != 1 or logits.shape[0] != targets.shape[0]:
        raise CNNTrainingError("logits and targets must have shapes [N,K] and [N]")
    if logits.shape[0] == 0 or logits.shape[1] == 0:
        raise CNNTrainingError("logits must contain at least one frame and state")
    if valid_mask is None:
        mask = torch.ones_like(targets, dtype=torch.bool)
    else:
        mask = valid_mask.to(device=targets.device, dtype=torch.bool)
        if mask.ndim != 1 or len(mask) != len(targets):
            raise CNNTrainingError("valid_mask must have shape [N]")
    if not bool(mask.any()):
        raise CNNTrainingError("a frame batch must contain at least one valid target")
    selected_targets = targets[mask].long()
    selected_logits = logits[mask]
    if bool(((selected_targets < 0) | (selected_targets >= logits.shape[1])).any()):
        raise CNNTrainingError("valid targets contain a state ID outside the CNN output range")
    return nn.functional.cross_entropy(selected_logits, selected_targets, reduction="mean")


class LogicalBatchScheduler:
    """Apply a staircase LR decay after a fixed number of optimizer updates."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        decay_factor: float = 0.92,
        interval_steps: int = 4_000,
    ) -> None:
        if not 0 < decay_factor <= 1 or interval_steps <= 0:
            raise CNNTrainingError("scheduler decay and interval must be positive")
        self.optimizer = optimizer
        self.decay_factor = float(decay_factor)
        self.interval_steps = int(interval_steps)
        self.optimizer_steps = 0
        self.decay_count = 0

    def step(self) -> None:
        self.optimizer_steps += 1
        threshold = (self.decay_count + 1) * self.interval_steps
        while self.optimizer_steps >= threshold:
            for group in self.optimizer.param_groups:
                group["lr"] *= self.decay_factor
            self.decay_count += 1
            threshold = (self.decay_count + 1) * self.interval_steps

    def state_dict(self) -> dict[str, int | float]:
        return {
            "decay_factor": self.decay_factor,
            "interval_steps": self.interval_steps,
            "optimizer_steps": self.optimizer_steps,
            "decay_count": self.decay_count,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        if float(state["decay_factor"]) != self.decay_factor:
            raise CNNTrainingError("scheduler decay_factor does not match checkpoint")
        if int(state["interval_steps"]) != self.interval_steps:
            raise CNNTrainingError("scheduler interval_steps does not match checkpoint")
        steps = int(state["optimizer_steps"])
        decays = int(state["decay_count"])
        if steps < 0 or decays != steps // self.interval_steps:
            raise CNNTrainingError("scheduler counters are inconsistent")
        self.optimizer_steps = steps
        self.decay_count = decays


class FrameBatchTrainer:
    """Train frame batches with gradient accumulation and epoch-boundary resume."""

    def __init__(
        self,
        model: nn.Module,
        *,
        device: str | torch.device = "cpu",
        learning_rate: float = 0.01,
        momentum: float = 0.9,
        weight_decay: float = 0.0001,
        logical_batch_frames: int = 1_000,
        physical_batch_frames: int = 64,
        lr_decay_factor: float = 0.92,
        lr_decay_interval: int = 4_000,
        data_hash: str = "",
        config_hash: str = "",
        provenance: Mapping[str, Any] | None = None,
    ) -> None:
        if learning_rate <= 0 or momentum < 0 or weight_decay < 0:
            raise CNNTrainingError("SGD parameters are outside their valid range")
        if logical_batch_frames <= 0 or physical_batch_frames <= 0:
            raise CNNTrainingError("logical and physical batch sizes must be positive")
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=float(learning_rate),
            momentum=float(momentum),
            weight_decay=float(weight_decay),
        )
        self.scheduler = LogicalBatchScheduler(
            self.optimizer,
            decay_factor=lr_decay_factor,
            interval_steps=lr_decay_interval,
        )
        self.logical_batch_frames = int(logical_batch_frames)
        self.physical_batch_frames = int(physical_batch_frames)
        self.data_hash = str(data_hash)
        self.config_hash = str(config_hash)
        self.provenance = dict(provenance or {})
        self.epoch = 0
        self.valid_frames_seen = 0
        self.singleton_bn_fallbacks = 0

    def train_logical_batch(
        self,
        frames: torch.Tensor | np.ndarray,
        targets: torch.Tensor | np.ndarray,
    ) -> dict[str, float | int]:
        """Accumulate microbatch gradients and make exactly one SGD update."""
        values = torch.as_tensor(frames, dtype=torch.float32, device=self.device)
        labels = torch.as_tensor(targets, dtype=torch.long, device=self.device)
        if values.ndim < 2 or labels.ndim != 1 or len(values) != len(labels) or not len(labels):
            raise CNNTrainingError("frames and targets must contain the same non-empty frame count")
        if len(labels) > self.logical_batch_frames:
            raise CNNTrainingError(
                f"logical batch has {len(labels)} frames; configured limit is {self.logical_batch_frames}"
            )
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total = len(labels)
        weighted_loss = 0.0
        slices = list(_microbatch_slices(total, self.physical_batch_frames))
        for start, end in slices:
            singleton_batch_norms: list[nn.BatchNorm2d] = []
            if end - start == 1:
                singleton_batch_norms = [
                    module for module in self.model.modules()
                    if isinstance(module, nn.BatchNorm2d) and module.training
                ]
                for module in singleton_batch_norms:
                    module.eval()
                self.singleton_bn_fallbacks += int(bool(singleton_batch_norms))
            logits = self.model(values[start:end])
            loss = masked_frame_cross_entropy(logits, labels[start:end])
            (loss * ((end - start) / total)).backward()
            weighted_loss += float(loss.detach().cpu()) * ((end - start) / total)
            for module in singleton_batch_norms:
                module.train()
        self.optimizer.step()
        self.scheduler.step()
        self.valid_frames_seen += total
        return {
            "loss": weighted_loss,
            "valid_frames": total,
            "physical_microbatches": len(slices),
            "optimizer_steps": self.scheduler.optimizer_steps,
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
        }

    def train_epoch(
        self,
        frame_sequences: Iterable[tuple[torch.Tensor | np.ndarray, torch.Tensor | np.ndarray]],
    ) -> dict[str, float | int]:
        """Consume frame sequences, keeping logical batches independent of line boundaries."""
        image_buffer: list[torch.Tensor] = []
        label_buffer: list[torch.Tensor] = []
        buffered = 0
        losses: list[tuple[float, int]] = []
        for frames, targets in frame_sequences:
            values = torch.as_tensor(frames, dtype=torch.float32)
            labels = torch.as_tensor(targets, dtype=torch.long)
            if values.ndim < 2 or labels.ndim != 1 or len(values) != len(labels):
                raise CNNTrainingError("each training sequence must have aligned frames and labels")
            offset = 0
            while offset < len(labels):
                take = min(self.logical_batch_frames - buffered, len(labels) - offset)
                image_buffer.append(values[offset:offset + take])
                label_buffer.append(labels[offset:offset + take])
                buffered += take
                offset += take
                if buffered == self.logical_batch_frames:
                    report = self.train_logical_batch(torch.cat(image_buffer), torch.cat(label_buffer))
                    losses.append((float(report["loss"]), int(report["valid_frames"])))
                    image_buffer, label_buffer, buffered = [], [], 0
        if buffered:
            report = self.train_logical_batch(torch.cat(image_buffer), torch.cat(label_buffer))
            losses.append((float(report["loss"]), int(report["valid_frames"])))
        self.epoch += 1
        frame_count = sum(count for _, count in losses)
        return {
            "epoch": self.epoch,
            "valid_frames": frame_count,
            "mean_loss": (
                sum(loss * count for loss, count in losses) / frame_count
                if frame_count else float("nan")
            ),
            "optimizer_steps": self.scheduler.optimizer_steps,
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
            "singleton_bn_fallbacks": self.singleton_bn_fallbacks,
        }

    def save_checkpoint(self, path: str | Path) -> Path:
        """Atomically save model, optimizer, scheduler, RNG, and provenance."""
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "data_hash": self.data_hash,
            "config_hash": self.config_hash,
            "provenance": self.provenance,
            "num_states": _model_num_states(self.model),
            "epoch": self.epoch,
            "valid_frames_seen": self.valid_frames_seen,
            "singleton_bn_fallbacks": self.singleton_bn_fallbacks,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", prefix=f".{output.name}.", suffix=".tmp", dir=output.parent, delete=False
            ) as handle:
                temporary = Path(handle.name)
                torch.save(payload, handle)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, output)
            temporary = None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return output

    def load_checkpoint(self, path: str | Path) -> None:
        """Restore a checkpoint only when the data, config, and output head match."""
        try:
            payload = torch.load(path, map_location=self.device, weights_only=False)
        except (OSError, RuntimeError, ValueError) as exc:
            raise CNNTrainingError(f"Cannot load CNN checkpoint {path}: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("schema_version") != 1:
            raise CNNTrainingError("Unsupported or malformed CNN checkpoint")
        for key, expected in (
            ("data_hash", self.data_hash),
            ("config_hash", self.config_hash),
            ("num_states", _model_num_states(self.model)),
        ):
            if payload.get(key) != expected:
                raise CNNTrainingError(
                    f"CNN checkpoint {key} mismatch: expected {expected!r}, found {payload.get(key)!r}"
                )
        if payload.get("provenance") != self.provenance:
            raise CNNTrainingError("CNN checkpoint runtime/input provenance does not match")
        try:
            self.model.load_state_dict(payload["model_state_dict"], strict=True)
            self.optimizer.load_state_dict(payload["optimizer_state_dict"])
            self.scheduler.load_state_dict(payload["scheduler_state_dict"])
            self.epoch = int(payload["epoch"])
            self.valid_frames_seen = int(payload["valid_frames_seen"])
            self.singleton_bn_fallbacks = int(payload.get("singleton_bn_fallbacks", 0))
            torch.set_rng_state(payload["torch_rng_state"].cpu())
            np.random.set_state(payload["numpy_rng_state"])
            random.setstate(payload["python_rng_state"])
            if payload.get("cuda_rng_state") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(payload["cuda_rng_state"])
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            raise CNNTrainingError(f"Malformed CNN checkpoint state: {exc}") from exc


def _microbatch_slices(length: int, limit: int) -> Iterable[tuple[int, int]]:
    """Yield physical batches; singleton tails use frozen BatchNorm statistics."""
    for start in range(0, length, limit):
        yield start, min(length, start + limit)


def _model_num_states(model: nn.Module) -> int | None:
    value = getattr(model, "num_states", None)
    if value is not None:
        return int(value)
    output = getattr(model, "fc2", None)
    return int(output.out_features) if isinstance(output, nn.Linear) else None
