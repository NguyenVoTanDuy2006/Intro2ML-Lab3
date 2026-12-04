"""Writer-ID pretraining runner and auditable SEN learning-rate schedule."""

from __future__ import annotations

import os
import random
import hashlib
import platform
import resource
import shutil
import tempfile
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from lab3.chinese.training.sen_data import collate_sequences, masked_idl_loss
from lab3.chinese.artifacts import load_json_artifact, stable_fingerprint, write_json_artifact
from lab3.chinese.data.manifest import Sample, StageManifest
from lab3.chinese.data.readers import FrameReader
from lab3.chinese.evaluation.writer_metrics import writer_metrics
from lab3.chinese.models.sen import SEN


class SENTrainingError(ValueError):
    """Raised when a SEN run or scheduler configuration is invalid."""


class SENBatchTrainer:
    """Accumulate physical image microbatches into effective SEN image batches."""

    def __init__(
        self,
        model: nn.Module,
        *,
        device: str | torch.device = "cpu",
        learning_rate: float = 0.1,
        momentum: float = 0.9,
        weight_decay: float = 0.0001,
        logical_batch_images: int = 64,
        physical_batch_images: int = 8,
        decay_unit: str = "valid_frames_seen",
        decay_interval: int = 4_000_000,
        decay_factor: float = 0.92,
        data_hash: str = "",
        config_hash: str = "",
        provenance: Mapping[str, Any] | None = None,
    ) -> None:
        if learning_rate <= 0 or momentum < 0 or weight_decay < 0:
            raise SENTrainingError("SGD hyperparameters are outside their valid range")
        if logical_batch_images <= 0 or physical_batch_images <= 0:
            raise SENTrainingError("logical and physical SEN image batches must be positive")
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = torch.optim.SGD(
            self.model.parameters(), lr=float(learning_rate),
            momentum=float(momentum), weight_decay=float(weight_decay),
        )
        self.scheduler = SENLearningRateScheduler(
            self.optimizer, decay_unit=decay_unit, interval=decay_interval,
            decay_factor=decay_factor,
        )
        self.logical_batch_images = int(logical_batch_images)
        self.physical_batch_images = int(physical_batch_images)
        self.data_hash = str(data_hash)
        self.config_hash = str(config_hash)
        self.provenance = dict(provenance or {})
        self.epoch = 0
        self.best_epoch = 0
        self.best_dev_idl = float("inf")
        self.best_dev_accuracy: float | None = None
        self.patience_count = 0
        self.singleton_bn_fallbacks = 0

    def train_logical_batch(
        self,
        sequences: list[tuple[np.ndarray | torch.Tensor, int]],
    ) -> dict[str, float | int]:
        if not sequences or len(sequences) > self.logical_batch_images:
            raise SENTrainingError("logical SEN batch must contain 1..logical_batch_images images")
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total_images = len(sequences)
        total_frames = sum(len(frames) for frames, _writer_id in sequences)
        if total_frames <= 0:
            raise SENTrainingError("SEN logical batch contains no valid frames")
        weighted_loss = 0.0
        physical_count = 0
        for start in range(0, total_images, self.physical_batch_images):
            group = sequences[start:start + self.physical_batch_images]
            frames, lengths, writer_ids = collate_sequences(group)
            frames = frames.to(self.device)
            lengths = lengths.to(self.device)
            writer_ids = writer_ids.to(self.device)
            valid_frames = int(lengths.sum().item())
            singleton_batch_norms: list[nn.BatchNorm2d] = []
            if valid_frames == 1:
                singleton_batch_norms = [
                    module for module in self.model.modules()
                    if isinstance(module, nn.BatchNorm2d) and module.training
                ]
                for module in singleton_batch_norms:
                    module.eval()
                self.singleton_bn_fallbacks += int(bool(singleton_batch_norms))
            logits = self.model(frames, lengths)
            loss = masked_idl_loss(logits, writer_ids)
            (loss * (len(group) / total_images)).backward()
            weighted_loss += float(loss.detach().cpu()) * (len(group) / total_images)
            for module in singleton_batch_norms:
                module.train()
            physical_count += 1
        self.optimizer.step()
        self.scheduler.step(valid_frames=total_frames, images=total_images)
        return {
            "idl_loss": weighted_loss,
            "valid_images": total_images,
            "valid_frames": total_frames,
            "physical_microbatches": physical_count,
            "optimizer_steps": self.scheduler.optimizer_steps,
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
        }

    def train_epoch(
        self,
        sequences: Any,
    ) -> dict[str, float | int]:
        losses: list[tuple[float, int]] = []
        batch: list[tuple[np.ndarray | torch.Tensor, int]] = []
        for record in sequences:
            batch.append(record)
            if len(batch) == self.logical_batch_images:
                report = self.train_logical_batch(batch)
                losses.append((float(report["idl_loss"]), int(report["valid_images"])))
                batch = []
        if batch:
            report = self.train_logical_batch(batch)
            losses.append((float(report["idl_loss"]), int(report["valid_images"])))
        self.epoch += 1
        image_count = sum(count for _, count in losses)
        return {
            "epoch": self.epoch,
            "valid_images": image_count,
            "mean_idl_loss": (
                sum(loss * count for loss, count in losses) / image_count
                if image_count else float("nan")
            ),
            "valid_frames_seen": self.scheduler.valid_frames_seen,
            "images_seen": self.scheduler.images_seen,
            "optimizer_steps": self.scheduler.optimizer_steps,
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
            "singleton_bn_fallbacks": self.singleton_bn_fallbacks,
        }

    def save_checkpoint(self, path: str | Path) -> Path:
        """Atomically save weights, optimizer, both counters, RNG, and selection state."""
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "data_hash": self.data_hash,
            "config_hash": self.config_hash,
            "num_writers": _model_num_writers(self.model),
            "epoch": self.epoch,
            "best_epoch": self.best_epoch,
            "best_dev_idl": self.best_dev_idl,
            "best_dev_accuracy": self.best_dev_accuracy,
            "patience_count": self.patience_count,
            "singleton_bn_fallbacks": self.singleton_bn_fallbacks,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "provenance": self.provenance,
            "torch_rng_state": torch.get_rng_state(),
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        temporary: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb", prefix=f".{output.name}.", suffix=".tmp", dir=output.parent, delete=False
            ) as destination:
                temporary = Path(destination.name)
                torch.save(payload, destination)
                destination.flush()
                os.fsync(destination.fileno())
            os.replace(temporary, output)
            temporary = None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return output

    def load_checkpoint(self, path: str | Path) -> None:
        try:
            payload = torch.load(path, map_location=self.device, weights_only=False)
        except (OSError, RuntimeError, ValueError) as exc:
            raise SENTrainingError(f"Cannot load SEN checkpoint {path}: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("schema_version") != 1:
            raise SENTrainingError("Unsupported or malformed SEN checkpoint")
        for key, expected in (
            ("data_hash", self.data_hash),
            ("config_hash", self.config_hash),
            ("num_writers", _model_num_writers(self.model)),
            ("provenance", self.provenance),
        ):
            if payload.get(key) != expected:
                raise SENTrainingError(f"SEN checkpoint {key} does not match this run")
        try:
            self.model.load_state_dict(payload["model_state_dict"], strict=True)
            self.optimizer.load_state_dict(payload["optimizer_state_dict"])
            self.scheduler.load_state_dict(payload["scheduler_state_dict"])
            self.epoch = int(payload["epoch"])
            self.best_epoch = int(payload["best_epoch"])
            self.best_dev_idl = float(payload["best_dev_idl"])
            value = payload.get("best_dev_accuracy")
            self.best_dev_accuracy = None if value is None else float(value)
            self.patience_count = int(payload["patience_count"])
            self.singleton_bn_fallbacks = int(payload.get("singleton_bn_fallbacks", 0))
            torch.set_rng_state(payload["torch_rng_state"].cpu())
            np.random.set_state(payload["numpy_rng_state"])
            random.setstate(payload["python_rng_state"])
            if payload.get("cuda_rng_state") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(payload["cuda_rng_state"])
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            raise SENTrainingError(f"Malformed SEN checkpoint state: {exc}") from exc


class SENLearningRateScheduler:
    """Decay SGD by 0.92 at each crossed cumulative frame or image threshold."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        *,
        decay_unit: str = "valid_frames_seen",
        interval: int = 4_000_000,
        decay_factor: float = 0.92,
    ) -> None:
        if decay_unit not in {"valid_frames_seen", "images_seen"}:
            raise SENTrainingError("decay_unit must be 'valid_frames_seen' or 'images_seen'")
        if interval <= 0 or not 0 < decay_factor <= 1:
            raise SENTrainingError("scheduler interval and decay_factor must be positive")
        if not optimizer.param_groups:
            raise SENTrainingError("optimizer must contain at least one parameter group")
        self.optimizer = optimizer
        self.decay_unit = decay_unit
        self.interval = int(interval)
        self.decay_factor = float(decay_factor)
        self.base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        self.valid_frames_seen = 0
        self.images_seen = 0
        self.optimizer_steps = 0
        self.decay_count = 0

    def step(self, *, valid_frames: int, images: int) -> None:
        if valid_frames < 0 or images < 0 or not (valid_frames or images):
            raise SENTrainingError("scheduler updates require non-negative frame/image counts")
        self.valid_frames_seen += int(valid_frames)
        self.images_seen += int(images)
        self.optimizer_steps += 1
        observed = self.valid_frames_seen if self.decay_unit == "valid_frames_seen" else self.images_seen
        target_decays = observed // self.interval
        while self.decay_count < target_decays:
            for group in self.optimizer.param_groups:
                group["lr"] *= self.decay_factor
            self.decay_count += 1

    def lr_for_counter(self, counter: int) -> tuple[float, ...]:
        if counter < 0:
            raise SENTrainingError("scheduler counter must be non-negative")
        return tuple(lr * self.decay_factor ** (counter // self.interval) for lr in self.base_lrs)

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay_unit": self.decay_unit,
            "interval": self.interval,
            "decay_factor": self.decay_factor,
            "base_lrs": list(self.base_lrs),
            "valid_frames_seen": self.valid_frames_seen,
            "images_seen": self.images_seen,
            "optimizer_steps": self.optimizer_steps,
            "decay_count": self.decay_count,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        for key, expected in (
            ("decay_unit", self.decay_unit),
            ("interval", self.interval),
            ("decay_factor", self.decay_factor),
            ("base_lrs", self.base_lrs),
        ):
            if state.get(key) != expected:
                raise SENTrainingError(f"scheduler {key} does not match checkpoint")
        frames = int(state["valid_frames_seen"])
        images = int(state["images_seen"])
        steps = int(state["optimizer_steps"])
        decays = int(state["decay_count"])
        selected = frames if self.decay_unit == "valid_frames_seen" else images
        if min(frames, images, steps, decays) < 0 or decays != selected // self.interval:
            raise SENTrainingError("scheduler checkpoint counters are inconsistent")
        if len(self.optimizer.param_groups) != len(self.base_lrs):
            raise SENTrainingError("scheduler optimizer group count differs from checkpoint")
        self.valid_frames_seen = frames
        self.images_seen = images
        self.optimizer_steps = steps
        self.decay_count = decays
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs, strict=True):
            group["lr"] = base_lr * self.decay_factor**decays


def _model_num_writers(model: nn.Module) -> int | None:
    value = getattr(model, "num_writers", None)
    if value is not None:
        return int(value)
    classifier = getattr(model, "classifier", None)
    return int(classifier.out_features) if isinstance(classifier, nn.Linear) else None


class SENTrainingRunner:
    """Pretrain SEN on its writer-class manifests and select with dev IDL."""

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        samples: Iterable[Sample],
        stage_manifests: Mapping[str, StageManifest],
        frame_reader: FrameReader,
        artifact_root: str | Path | None = None,
        model: SEN | None = None,
    ) -> None:
        self.config = dict(config)
        self.samples = {sample.sample_id: sample for sample in samples}
        self.stage_manifests = dict(stage_manifests)
        self.frame_reader = frame_reader
        root = artifact_root or self.config.get("artifact_root", "artifacts/chinese")
        self.artifact_root = Path(root).expanduser().resolve()
        self.run_root = self.artifact_root / str(self.config.get("mode", "unknown"))
        self.sen_config = dict(self.config.get("sen", {}))
        self.budget = dict(self.config.get("budget", {}))
        all_writer_ids = [sample.sen_writer_id for sample in self.samples.values() if sample.sen_writer_id is not None]
        self.num_writers = int(self.sen_config.get("num_writers", max(all_writer_ids, default=-1) + 1))
        self.model = model
        self._train_ids: tuple[str, ...] = ()
        self._dev_ids: tuple[str, ...] = ()
        self._data_hash = ""
        self._config_hash = ""
        self._provenance: dict[str, Any] = {}

    def run(self, stage: str | None = None) -> dict[str, Any]:
        selected = (stage or str(self.config.get("stage", "all"))).strip().lower()
        if selected == "preflight":
            return {"preflight": self.preflight()}
        if selected == "train":
            return {"train": self.train()}
        if selected == "evaluate":
            return {"evaluate": self.evaluate()}
        if selected == "all":
            if self.config.get("mode") == "preflight":
                return {"preflight": self.preflight()}
            training = self.train()
            if training["status"] != "completed":
                return {"train": training, "status": "interrupted"}
            return {"train": training, "evaluate": self.evaluate()}
        raise SENTrainingError(f"Unsupported SEN stage {selected!r}")

    def preflight(self) -> dict[str, Any]:
        train_ids = self._select_ids("sen_train", expected_role="train")
        dev_ids = self._select_ids("sen_dev", expected_role="dev")
        writer_report = self._validate_splits(train_ids, dev_ids)
        return {
            "stage": "sen_preflight",
            "status": "passed",
            "train_samples": len(train_ids),
            "dev_samples": len(dev_ids),
            "num_writers": self.num_writers,
            "writer_coverage": writer_report,
            "decay_unit": self.sen_config.get("decay_unit", "valid_frames_seen"),
            "lr_decay_interval": int(self.sen_config.get("lr_decay_interval", 4_000_000)),
        }

    def train(self) -> dict[str, Any]:
        started = time.monotonic()
        self._prepare_run()
        writer_coverage = self._validate_splits(self._train_ids, self._dev_ids)
        mode = str(self.config.get("mode", "unknown"))
        if not self._dev_ids and mode not in {"smoke"}:
            raise SENTrainingError("SEN checkpoint selection requires a non-empty dev manifest")
        max_epochs = int(self.sen_config.get("max_epochs", 50))
        patience = int(self.sen_config.get("early_stopping_patience", 5))
        min_delta = float(self.sen_config.get("early_stopping_min_delta", 0.0001))
        if max_epochs <= 0 or patience <= 0 or min_delta < 0:
            raise SENTrainingError("SEN epoch and early-stopping settings are invalid")

        seed = int(self.config.get("seed", 42))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        device = str(self.config.get("device", "cpu"))
        hidden_size = int(self.sen_config.get("hidden_size", 200))
        model = self.model or SEN(num_writers=self.num_writers, hidden_size=hidden_size)
        self.model = model
        if _model_num_writers(model) != self.num_writers:
            raise SENTrainingError("SEN classifier width does not match the writer map")
        trainer = SENBatchTrainer(
            model,
            device=device,
            learning_rate=float(self.sen_config.get("learning_rate", 0.1)),
            momentum=float(self.sen_config.get("momentum", 0.9)),
            weight_decay=float(self.sen_config.get("weight_decay", 0.0001)),
            logical_batch_images=int(self.sen_config.get("logical_batch_images", 64)),
            physical_batch_images=int(self.sen_config.get("physical_batch_images", 8)),
            decay_unit=str(self.sen_config.get("decay_unit", "valid_frames_seen")),
            decay_interval=int(self.sen_config.get("lr_decay_interval", 4_000_000)),
            decay_factor=float(self.sen_config.get("lr_decay_factor", 0.92)),
            data_hash=self._data_hash,
            config_hash=self._config_hash,
            provenance=self._provenance,
        )
        stage_dir = self.run_root / "sen"
        stage_dir.mkdir(parents=True, exist_ok=True)
        latest_path = stage_dir / "last_checkpoint.pt"
        best_path = stage_dir / "best_checkpoint.pt"
        resume = str(self.config.get("resume", "off"))
        if latest_path.is_file() and resume == "off":
            raise SENTrainingError(f"SEN checkpoint already exists at {latest_path}; enable resume or use another artifact root")
        if latest_path.is_file() and resume != "off":
            selected = Path(resume) if resume not in {"auto", "off"} else latest_path
            trainer.load_checkpoint(selected)

        history: list[dict[str, Any]] = []
        prior_report_path = stage_dir / "sen_report.json"
        if resume != "off" and prior_report_path.is_file():
            try:
                previous = load_json_artifact(prior_report_path)["payload"]
                if previous.get("data_hash") == self._data_hash and previous.get("config_hash") == self._config_hash:
                    history.extend(previous.get("lr_trajectory", []))
            except (OSError, ValueError, KeyError):
                history = []
        failures: dict[str, str] = {}
        bucket_size = int(self.sen_config.get("length_bucket_multiplier", 20))
        while trainer.epoch < max_epochs:
            epoch = trainer.epoch + 1
            sampler = self._sampler(self._train_ids, trainer.logical_batch_images, bucket_size, seed)
            sequences = self._read_train_sequences(sampler, epoch, failures)
            train_report = trainer.train_epoch(sequences)
            if not train_report["valid_images"]:
                raise SENTrainingError("SEN epoch read no valid training images")
            dev_report = self._evaluate_model(trainer.model, self._dev_ids, device) if self._dev_ids else None
            selected_best = False
            if dev_report is not None:
                dev_idl = float(dev_report["idl_loss"])
                if dev_idl < trainer.best_dev_idl - min_delta:
                    trainer.best_dev_idl = dev_idl
                    trainer.best_dev_accuracy = float(dev_report["top1_accuracy"])
                    trainer.best_epoch = trainer.epoch
                    trainer.patience_count = 0
                    selected_best = True
                else:
                    trainer.patience_count += 1
            else:
                # Smoke-only fallback: checkpoint mechanics are exercised without claiming dev selection.
                trainer.best_epoch = trainer.epoch
                trainer.best_dev_idl = float("inf")
                trainer.best_dev_accuracy = None
                selected_best = True

            selected_unit_count = (
                trainer.scheduler.valid_frames_seen
                if trainer.scheduler.decay_unit == "valid_frames_seen"
                else trainer.scheduler.images_seen
            )
            epoch_record = {
                "epoch": trainer.epoch,
                "train": train_report,
                "dev": dev_report,
                "selected_best": selected_best,
                "learning_rate": float(trainer.optimizer.param_groups[0]["lr"]),
                "lr_if_valid_frames_seen": trainer.scheduler.lr_for_counter(
                    trainer.scheduler.valid_frames_seen
                ),
                "lr_if_images_seen": trainer.scheduler.lr_for_counter(trainer.scheduler.images_seen),
                "scheduler_selected_counter": selected_unit_count,
                "decay_count": trainer.scheduler.decay_count,
            }
            history.append(epoch_record)
            if selected_best:
                trainer.save_checkpoint(best_path)
            trainer.save_checkpoint(latest_path)
            if trainer.patience_count >= patience:
                break

        report = {
            "stage": "m3_sen",
            "status": "completed",
            "manifest_hash": self.stage_manifests["sen_train"].manifest_hash,
            "dev_manifest_hash": self.stage_manifests["sen_dev"].manifest_hash,
            "data_hash": self._data_hash,
            "config_hash": self._config_hash,
            "writer_coverage": writer_coverage,
            "num_writers": self.num_writers,
            "train_samples": len(self._train_ids),
            "dev_samples": len(self._dev_ids),
            "failed_samples": len(failures),
            "failures": failures,
            "epochs_completed": trainer.epoch,
            "best_epoch": trainer.best_epoch,
            "best_dev_idl": None if not np.isfinite(trainer.best_dev_idl) else trainer.best_dev_idl,
            "best_dev_top1_accuracy": trainer.best_dev_accuracy,
            "checkpoint_selection": "dev_idl" if self._dev_ids else "smoke_latest_without_dev",
            "valid_frames_seen": trainer.scheduler.valid_frames_seen,
            "images_seen": trainer.scheduler.images_seen,
            "optimizer_steps": trainer.scheduler.optimizer_steps,
            "decay_unit": trainer.scheduler.decay_unit,
            "decay_count": trainer.scheduler.decay_count,
            "lr_trajectory": history,
            "singleton_bn_fallbacks": trainer.singleton_bn_fallbacks,
            "best_checkpoint": str(best_path),
            "last_checkpoint": str(latest_path),
            "resume_granularity": "epoch_boundary",
            "provenance": trainer.provenance,
            "resources": _resource_snapshot(self.artifact_root, device),
            "elapsed_seconds": time.monotonic() - started,
        }
        write_json_artifact(stage_dir / "sen_report.json", report)
        return report

    def evaluate(self) -> dict[str, Any]:
        self._prepare_run()
        if not self._dev_ids:
            return {
                "stage": "sen_evaluate",
                "status": "empty_dev_manifest",
                "manifest_hash": self.stage_manifests["sen_dev"].manifest_hash,
                "idl_loss": None,
                "top1_accuracy": None,
            }
        stage_dir = self.run_root / "sen"
        checkpoint = stage_dir / "best_checkpoint.pt"
        if not checkpoint.is_file():
            raise SENTrainingError(f"Best SEN checkpoint is missing: {checkpoint}")
        model = self.model or SEN(
            num_writers=self.num_writers,
            hidden_size=int(self.sen_config.get("hidden_size", 200)),
        )
        trainer = SENBatchTrainer(
            model,
            device=str(self.config.get("device", "cpu")),
            learning_rate=float(self.sen_config.get("learning_rate", 0.1)),
            momentum=float(self.sen_config.get("momentum", 0.9)),
            weight_decay=float(self.sen_config.get("weight_decay", 0.0001)),
            logical_batch_images=int(self.sen_config.get("logical_batch_images", 64)),
            physical_batch_images=int(self.sen_config.get("physical_batch_images", 8)),
            decay_unit=str(self.sen_config.get("decay_unit", "valid_frames_seen")),
            decay_interval=int(self.sen_config.get("lr_decay_interval", 4_000_000)),
            decay_factor=float(self.sen_config.get("lr_decay_factor", 0.92)),
            data_hash=self._data_hash,
            config_hash=self._config_hash,
            provenance=self._provenance,
        )
        trainer.load_checkpoint(checkpoint)
        dev = self._evaluate_model(trainer.model, self._dev_ids, str(self.config.get("device", "cpu")))
        report = {
            "stage": "sen_evaluate",
            "status": "completed" if dev is not None else "empty_dev_manifest",
            "manifest_hash": self.stage_manifests["sen_dev"].manifest_hash,
            "checkpoint": str(checkpoint),
            **(dev or {"idl_loss": None, "top1_accuracy": None, "valid_images": 0}),
        }
        write_json_artifact(stage_dir / "sen_dev_report.json", report)
        return report

    def _prepare_run(self) -> None:
        self._train_ids = self._select_ids("sen_train", expected_role="train")
        self._dev_ids = self._select_ids("sen_dev", expected_role="dev")
        if not self._train_ids:
            raise SENTrainingError("SEN training manifest is empty")
        if self.config.get("mode") == "train" and self.num_writers != 1_836:
            raise SENTrainingError(
                f"full SEN training requires the published 1,836 writer classes; found {self.num_writers}"
            )
        if self.config.get("mode") == "train":
            train_writer_ids = {
                self.samples[sample_id].sen_writer_id for sample_id in self._train_ids
            }
            if train_writer_ids != set(range(1_836)):
                raise SENTrainingError(
                    "full SEN training requires all 1,836 writer classes in the train manifest; "
                    f"found {len(train_writer_ids)}"
                )
        if self.num_writers <= 0 or any(
            self.samples[sample_id].sen_writer_id is None
            or self.samples[sample_id].sen_writer_id >= self.num_writers
            for sample_id in (*self._train_ids, *self._dev_ids)
        ):
            raise SENTrainingError("SEN sample writer IDs do not fit the configured classifier")
        self._validate_splits(self._train_ids, self._dev_ids)
        self._data_hash = stable_fingerprint({
            "train_manifest_hash": self.stage_manifests["sen_train"].manifest_hash,
            "train_ids": self._train_ids,
            "dev_ids": self._dev_ids,
            "writer_ids": [(sample_id, self.samples[sample_id].sen_writer_id) for sample_id in self._train_ids],
            "frame_options": getattr(self.frame_reader, "frame_options", {}),
        })
        self._config_hash = stable_fingerprint({
            "architecture": "sen_custom_gru_v1",
            "sen": self.sen_config,
            "seed": int(self.config.get("seed", 42)),
            "num_writers": self.num_writers,
            "dev_manifest_hash": self.stage_manifests["sen_dev"].manifest_hash,
        })
        self._provenance = _runtime_provenance(
            str(self.config.get("device", "cpu")),
            self._data_hash,
            self.stage_manifests["sen_dev"].manifest_hash,
        )

    def _select_ids(self, key: str, *, expected_role: str) -> tuple[str, ...]:
        try:
            manifest = self.stage_manifests[key]
        except KeyError as exc:
            raise SENTrainingError(f"Required SEN manifest {key!r} is missing") from exc
        if manifest.split_role != expected_role:
            raise SENTrainingError(f"SEN manifest {key!r} must have split_role={expected_role!r}")
        unknown = set(manifest.sample_ids) - set(self.samples)
        if unknown:
            raise SENTrainingError(f"SEN manifest {key!r} references unknown sample IDs")
        if expected_role == "train" and any(
            "icdar" in self.samples[sample_id].source_dataset.lower() for sample_id in manifest.sample_ids
        ):
            raise SENTrainingError("ICDAR samples cannot enter SEN training")
        maximum = int(self.budget.get("max_writer_samples", -1))
        if maximum == -1 and self.config.get("mode") != "train":
            raise SENTrainingError("uncapped SEN sample budget is allowed only in train mode")
        return tuple(manifest.sample_ids if maximum < 0 else manifest.sample_ids[:maximum])

    def _validate_splits(self, train_ids: tuple[str, ...], dev_ids: tuple[str, ...]) -> dict[str, int]:
        from lab3.chinese.training.sen_data import validate_sen_writer_split

        try:
            return validate_sen_writer_split(
                (self.samples[sample_id] for sample_id in train_ids),
                (self.samples[sample_id] for sample_id in dev_ids),
            )
        except ValueError as exc:
            raise SENTrainingError(str(exc)) from exc

    def _sampler(
        self,
        sample_ids: tuple[str, ...],
        batch_size: int,
        bucket_multiplier: int,
        seed: int,
    ):
        from lab3.chinese.training.sen_data import LengthBucketBatchSampler

        lengths = [_estimated_sequence_length(self.samples[sample_id]) for sample_id in sample_ids]
        return LengthBucketBatchSampler(
            lengths, batch_size=batch_size, seed=seed, bucket_multiplier=bucket_multiplier
        )

    def _read_train_sequences(
        self,
        sampler: Any,
        epoch: int,
        failures: dict[str, str],
    ):
        for indices in sampler.batches(epoch=epoch):
            for index in indices:
                sample_id = self._train_ids[index]
                sample = self.samples[sample_id]
                try:
                    plan = self.frame_reader.read_frames(sample_id)
                    yield plan.cnn_frames, int(sample.sen_writer_id)
                except Exception as exc:
                    failures[sample_id] = f"{type(exc).__name__}: {exc}"

    def _evaluate_model(self, model: nn.Module, sample_ids: tuple[str, ...], device: str) -> dict[str, Any] | None:
        if not sample_ids:
            return None
        model.eval()
        batch_size = int(self.sen_config.get("eval_batch_images", self.sen_config.get("physical_batch_images", 8)))
        if batch_size <= 0:
            raise SENTrainingError("eval_batch_images must be positive")
        records: list[tuple[np.ndarray, int]] = []
        failures: list[str] = []
        loss_sum = 0.0
        correct = total = frames_seen = 0

        def evaluate_group(group: list[tuple[np.ndarray, int]]) -> None:
            nonlocal loss_sum, correct, total, frames_seen
            from lab3.chinese.training.sen_data import collate_sequences

            frames, lengths, writer_ids = collate_sequences(group)
            frames = frames.to(device)
            lengths = lengths.to(device)
            writer_ids = writer_ids.to(device)
            with torch.inference_mode():
                logits = model(frames, lengths)
                loss_sum += float(nn.functional.cross_entropy(logits, writer_ids, reduction="sum").cpu())
                metrics = writer_metrics(logits, writer_ids)
            correct += metrics.correct
            total += metrics.total
            frames_seen += int(lengths.sum().item())

        for sample_id in sample_ids:
            sample = self.samples[sample_id]
            try:
                plan = self.frame_reader.read_frames(sample_id)
                records.append((plan.cnn_frames, int(sample.sen_writer_id)))
                if len(records) >= batch_size:
                    evaluate_group(records)
                    records = []
            except Exception as exc:
                failures.append(f"{sample_id}: {type(exc).__name__}: {exc}")
        if records:
            evaluate_group(records)
        if total == 0:
            raise SENTrainingError("SEN development set produced no readable samples")
        return {
            "idl_loss": loss_sum / total,
            "top1_accuracy": correct / total,
            "valid_images": total,
            "valid_frames": frames_seen,
            "failed_samples": len(failures),
            "failures": failures,
        }


def _estimated_sequence_length(sample: Sample) -> int:
    if sample.width <= 0 or sample.height <= 0:
        raise SENTrainingError(f"Sample {sample.sample_id} has invalid image dimensions")
    return max(1, int(round((sample.width / sample.height) * 20)))


def _runtime_provenance(device: str, train_hash: str, dev_hash: str) -> dict[str, Any]:
    package_dir = Path(__file__).resolve().parent.parent
    cuda_name = None
    if device.startswith("cuda") and torch.cuda.is_available():
        cuda_name = torch.cuda.get_device_name(torch.device(device))
    code_paths = (
        Path(__file__).resolve(),
        package_dir / "models" / "sen.py",
        package_dir / "training" / "sen_data.py",
    )
    return {
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "device": device,
        "accelerator_name": cuda_name,
        "train_manifest_hash": train_hash,
        "dev_manifest_hash": dev_hash,
        "implementation_hash": stable_fingerprint({path.name: _sha256_file(path) for path in code_paths}),
    }


def _resource_snapshot(root: Path, device: str) -> dict[str, Any]:
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    peak_bytes = peak if platform.system() == "Darwin" else peak * 1024
    disk = shutil.disk_usage(root if root.exists() else root.parent)
    result: dict[str, Any] = {"peak_rss_bytes": peak_bytes, "free_disk_bytes": disk.free, "device": device}
    if device.startswith("cuda") and torch.cuda.is_available():
        target = torch.device(device)
        result["peak_vram_bytes"] = int(torch.cuda.max_memory_allocated(target))
        result["vram_reserved_bytes"] = int(torch.cuda.max_memory_reserved(target))
    return result


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
