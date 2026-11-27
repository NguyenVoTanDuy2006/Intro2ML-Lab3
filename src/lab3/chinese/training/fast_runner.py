"""FAST source-checkpoint loading, valid-frame optimization, and resume support."""

from __future__ import annotations

import hashlib
import os
import platform
import random
import resource
import shutil
import tempfile
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from lab3.chinese.artifacts import load_json_artifact, stable_fingerprint, write_json_artifact
from lab3.chinese.data.manifest import Sample, StageManifest, Vocabulary
from lab3.chinese.data.readers import FrameReader
from lab3.chinese.evaluation.predictions import write_prediction_records
from lab3.chinese.hmm.decoder import cnn_logits_to_decoder_scores, decode_free
from lab3.chinese.models.cnn_phmm import CNNPHMM
from lab3.chinese.models.fast import FAST
from lab3.chinese.models.sen import SEN
from lab3.chinese.training.cnn_runner import CNNStageRunner
from lab3.chinese.training.fast_matrix import fast_config_hash
from lab3.chinese.training.sen_data import validate_sen_writer_split


class FASTTrainingError(ValueError):
    """Raised when FAST inputs, training batches, or checkpoints are incompatible."""


class FASTStageRunner:
    """Run FAST from validated M1/M2/M3 artifacts and aligned CASIA line records."""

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
        self.artifact_root = Path(
            artifact_root or self.config.get("artifact_root", "artifacts/chinese")
        ).expanduser().resolve()
        self.mode = str(self.config.get("mode", "unknown"))
        self.run_root = self.artifact_root / self.mode
        self.fast_config = dict(self.config.get("fast", {}))
        self.budget = dict(self.config.get("budget", {}))
        self.alignment_runner = self._make_alignment_loader()
        self._model: FAST | None = None
        self._source_hashes: dict[str, Any] = {}
        self._train_ids: tuple[str, ...] = ()
        self._dev_ids: tuple[str, ...] = ()
        self._data_hash = ""
        self._config_hash = ""
        self._source_code_hash = ""
        self._sen_split_report: dict[str, int] = {}
        self._run_dir: Path | None = None

    def run(self, stage: str | None = None) -> dict[str, Any]:
        selected = (stage or str(self.config.get("stage", "all"))).strip().lower()
        if selected == "preflight":
            return {"preflight": self.preflight()}
        if selected == "train":
            return {"train": self.train()}
        if selected == "dev_decode":
            return {"dev_decode": self.dev_decode()}
        if selected == "all":
            training = self.train()
            if training.get("status") != "completed":
                return {"train": training, "status": training.get("status", "session_complete")}
            return {"train": training, "dev_decode": self.dev_decode()}
        raise FASTTrainingError(f"Unsupported FAST stage {selected!r}")

    def preflight(self) -> dict[str, Any]:
        self._prepare()
        if not self._train_ids:
            raise FASTTrainingError("No aligned CASIA line samples are available for FAST preflight")
        return {
            "stage": "fast_preflight",
            "status": "passed",
            "train_line_count": len(self._train_ids),
            "dev_line_count": len(self._dev_ids),
            "train_manifest_hash": self.stage_manifests["fast_train"].manifest_hash,
            "dev_manifest_hash": self.stage_manifests["ocr_dev"].manifest_hash,
            "tied_state_count": int(self.alignment_runner._state_count),
            "parameter_counts": self._model.parameter_counts(),
            "fusion_strategy": self.fast_config.get("fusion_strategy", "connection_2"),
            "tau": int(self.fast_config.get("tau", 3)),
            "local_context": self.fast_config.get("local_context", "full_window"),
            "m2_hash": self._source_hashes["m2_hash"],
            "m3_hash": self._source_hashes["m3_hash"],
            "data_hash": self._data_hash,
            "config_hash": self._config_hash,
            "source_code_hash": self._source_code_hash,
            "sen_writer_split": self._sen_split_report,
            "run_directory": str(self._run_dir),
            "resources": _fast_resource_snapshot(self.artifact_root, self.config.get("device", "cpu")),
        }

    def train(self) -> dict[str, Any]:
        started = time.monotonic()
        self._prepare()
        if not self._train_ids:
            raise FASTTrainingError("No aligned CASIA line samples are available for FAST")
        target_epochs = int(self.fast_config.get("target_epochs", 1))
        session_epochs = int(self.fast_config.get("epochs_this_session", target_epochs))
        if target_epochs not in {1, 2} or session_epochs <= 0:
            raise FASTTrainingError("FAST core target_epochs must be 1 or 2 and session epochs positive")
        trainer = self._make_trainer(self._model)
        assert self._run_dir is not None
        self._run_dir.mkdir(parents=True, exist_ok=True)
        resume = str(self.config.get("resume", "auto"))
        checkpoints = {
            1: self._run_dir / "E13_epoch1.pt",
            2: self._run_dir / "E14_epoch2.pt",
        }
        existing = [path for path in checkpoints.values() if path.is_file()]
        if existing and resume == "off":
            raise FASTTrainingError(
                f"FAST checkpoints already exist under {self._run_dir}; enable resume or choose another run"
            )
        resume_checkpoint: str | None = None
        if resume != "off":
            if resume not in {"auto", "off"}:
                resume_path = Path(resume).expanduser().resolve()
                trainer.load_checkpoint(resume_path)
                resume_checkpoint = str(resume_path)
            else:
                available = [epoch for epoch, path in checkpoints.items() if path.is_file()]
                if available:
                    selected_epoch = max(available)
                    trainer.load_checkpoint(checkpoints[selected_epoch])
                    resume_checkpoint = str(checkpoints[selected_epoch])

        if trainer.epoch > target_epochs:
            raise FASTTrainingError("FAST checkpoint epoch exceeds target_epochs")
        stop_epoch = min(target_epochs, trainer.epoch + session_epochs)
        report_path = self._run_dir / "fast_report.json"
        epoch_reports: list[dict[str, Any]] = []
        if resume != "off" and report_path.is_file():
            try:
                prior = load_json_artifact(report_path)["payload"]
                if (
                    prior.get("data_hash") == self._data_hash
                    and prior.get("config_hash") == self._config_hash
                    and prior.get("m2_hash") == self._source_hashes["m2_hash"]
                    and prior.get("m3_hash") == self._source_hashes["m3_hash"]
                ):
                    epoch_reports.extend(prior.get("epoch_reports", []))
            except (OSError, KeyError, ValueError):
                epoch_reports = []
        while trainer.epoch < stop_epoch:
            epoch_number = trainer.epoch + 1
            epoch_report = trainer.train_epoch(self._training_batches(epoch_number))
            checkpoint_path = checkpoints.get(trainer.epoch)
            if checkpoint_path is None:
                raise FASTTrainingError("FAST core checkpoint epoch must be E13 or E14")
            if checkpoint_path.exists():
                raise FASTTrainingError(
                    f"Refusing to overwrite immutable FAST checkpoint: {checkpoint_path}"
                )
            trainer.save_checkpoint(checkpoint_path)
            dev_report = self._decode_dev(trainer.model, epoch_number=trainer.epoch)
            epoch_reports.append({
                "epoch": trainer.epoch,
                "optimizer_steps": trainer.optimizer_steps,
                "valid_frames_seen": trainer.valid_frames_seen,
                "checkpoint": str(checkpoint_path),
                "train": epoch_report,
                "dev": dev_report,
                "gpu_memory_bytes": _gpu_memory(self.config.get("device", "cpu")),
            })
        report = {
            "stage": "fast_joint",
            "status": "completed" if trainer.epoch >= target_epochs else "session_complete",
            "model_variant": {
                "without_global": "M4",
                "connection_1": "M5",
                "connection_2": "M6",
            }[str(self.fast_config.get("fusion_strategy", "connection_2"))],
            "fusion_strategy": self.fast_config.get("fusion_strategy", "connection_2"),
            "tau": int(self.fast_config.get("tau", 3)),
            "local_context": self.fast_config.get("local_context", "full_window"),
            "train_manifest_hash": self.stage_manifests["fast_train"].manifest_hash,
            "m1_manifest_hash": self.stage_manifests["m1_train"].manifest_hash,
            "dev_manifest_hash": self.stage_manifests["ocr_dev"].manifest_hash,
            "eval_protocol": str(self.config.get("eval_protocol", "casia_dev")),
            "alignment_hash": self.alignment_runner._alignment_hash,
            "m2_hash": self._source_hashes["m2_hash"],
            "m3_hash": self._source_hashes["m3_hash"],
            "data_hash": self._data_hash,
            "config_hash": self._config_hash,
            "source_code_hash": self._source_code_hash,
            "run_id": self._config_hash[:16],
            "parameter_counts": trainer.model.parameter_counts(),
            "sen_writer_split": self._sen_split_report,
            "epochs_completed": trainer.epoch,
            "epoch_reports": epoch_reports,
            "resume_checkpoint": resume_checkpoint,
            "checkpoints": {str(epoch): str(path) for epoch, path in checkpoints.items() if path.is_file()},
            "provenance": trainer.provenance,
            "resources": _fast_resource_snapshot(self.artifact_root, self.config.get("device", "cpu")),
            "elapsed_seconds": time.monotonic() - started,
        }
        write_json_artifact(self._run_dir / "fast_report.json", report)
        return report

    def dev_decode(self) -> dict[str, Any]:
        self._prepare()
        if self._model is None:
            raise FASTTrainingError("FAST model initialization did not complete")
        checkpoint = self._latest_checkpoint()
        if checkpoint is None:
            raise FASTTrainingError("FAST dev decoding requires an E13 or E14 checkpoint")
        trainer = self._make_trainer(self._model)
        trainer.load_checkpoint(checkpoint)
        return self._decode_dev(trainer.model, epoch_number=trainer.epoch)

    def _prepare(self) -> None:
        if self._model is not None:
            return
        required = ("m1_train", "fast_train", "ocr_dev", "sen_train", "sen_dev")
        missing = [name for name in required if name not in self.stage_manifests]
        if missing:
            raise FASTTrainingError(f"Missing FAST stage manifests: {', '.join(missing)}")
        self.alignment_runner._load_m1_artifacts()
        train_manifest = self.stage_manifests["m1_train"]
        if train_manifest.split_role != "train" or "icdar" in train_manifest.stage.lower():
            raise FASTTrainingError("FAST training requires the CASIA m1_train manifest")
        if self.stage_manifests["ocr_dev"].split_role != "dev":
            raise FASTTrainingError("FAST development manifest must have split_role='dev'")
        sample_ids = set(self.samples)
        for name in required:
            if set(self.stage_manifests[name].sample_ids) - sample_ids:
                raise FASTTrainingError(f"FAST manifest {name} references unknown samples")
        if self.stage_manifests["sen_train"].split_role != "train" or self.stage_manifests["sen_dev"].split_role != "dev":
            raise FASTTrainingError("SEN source manifests have invalid train/dev roles")
        if self.stage_manifests["fast_train"].split_role != "train":
            raise FASTTrainingError("FAST line manifest must have split_role='train'")
        if set(self.stage_manifests["fast_train"].sample_ids) - set(train_manifest.sample_ids):
            raise FASTTrainingError("FAST line manifest contains samples outside m1_train")
        if any(self.samples[sample_id].data_level != "line" for sample_id in self.stage_manifests["fast_train"].sample_ids):
            raise FASTTrainingError("FAST training manifest must contain line images only")

        m1_writers = {
            self.samples[sample_id].canonical_writer_id
            for sample_id in train_manifest.sample_ids
        }
        dev_writers = {
            self.samples[sample_id].canonical_writer_id
            for sample_id in self.stage_manifests["ocr_dev"].sample_ids
        }
        if m1_writers & dev_writers:
            raise FASTTrainingError("FAST OCR train/dev manifests share canonical writers")
        try:
            sen_split_report = validate_sen_writer_split(
                (self.samples[sample_id] for sample_id in self.stage_manifests["sen_train"].sample_ids),
                (self.samples[sample_id] for sample_id in self.stage_manifests["sen_dev"].sample_ids),
            )
        except ValueError as exc:
            raise FASTTrainingError(f"M3 source manifests are invalid: {exc}") from exc
        self._sen_split_report = sen_split_report

        labels = self.alignment_runner._alignment_labels or {}
        line_ids = [
            sample_id for sample_id in self.stage_manifests["fast_train"].sample_ids
            if sample_id in labels and self.samples[sample_id].data_level == "line"
        ]
        maximum = int(self.budget.get("max_lines", -1))
        if maximum >= 0:
            line_ids = line_ids[:maximum]
        self._train_ids = tuple(line_ids)
        self._dev_ids = tuple(
            sample_id for sample_id in self.stage_manifests["ocr_dev"].sample_ids
            if self.samples[sample_id].data_level == "line"
        )
        m2_path = self._source_checkpoint_path("m2", "cnn", "m2_checkpoint.pt")
        m3_path = self._source_checkpoint_path("m3", "sen", "best_checkpoint.pt")
        self._validate_source_reports(m2_path, m3_path)
        writer_ids = [sample.sen_writer_id for sample in self.samples.values() if sample.sen_writer_id is not None]
        expected_writers = int(
            self.config.get("sen", {}).get("num_writers", max(writer_ids, default=-1) + 1)
        )
        seed = int(self.config.get("seed", 42))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        self._model, self._source_hashes = load_fast_initialization(
            m2_path,
            m3_path,
            fusion_strategy=str(self.fast_config.get("fusion_strategy", "connection_2")),
            tau=int(self.fast_config.get("tau", 3)),
            local_context=str(self.fast_config.get("local_context", "full_window")),
            expected_num_writers=expected_writers,
        )
        self._data_hash = stable_fingerprint({
            "train_manifest_hash": self.stage_manifests["fast_train"].manifest_hash,
            "line_sample_ids": self._train_ids,
            "alignment_hash": self.alignment_runner._alignment_hash,
            "state_count": self.alignment_runner._state_count,
        })
        self._source_code_hash = _fast_source_code_hash()
        self._config_hash = fast_config_hash(
            self.fast_config,
            m2_hash=str(self._source_hashes["m2_hash"]),
            m3_hash=str(self._source_hashes["m3_hash"]),
            data_hash=self._data_hash,
            state_count=int(self.alignment_runner._state_count),
            source_code_hash=self._source_code_hash,
            seed=seed,
            eval_protocol=str(self.config.get("eval_protocol", "casia_dev")),
            dev_manifest_hash=self.stage_manifests["ocr_dev"].manifest_hash,
        )
        variant_id = self._config_hash[:16]
        self._run_dir = self.run_root / "fast" / variant_id

    def _make_alignment_loader(self) -> CNNStageRunner:
        loader_config = dict(self.config)
        loader_config["artifact_root"] = str(self.artifact_root)
        return CNNStageRunner(
            loader_config,
            samples=self.samples.values(),
            vocabulary=self.vocabulary,
            stage_manifests=self.stage_manifests,
            frame_reader=self.frame_reader,
            artifact_root=self.artifact_root,
        )

    def _source_checkpoint_path(self, model: str, stage_dir: str, filename: str) -> Path:
        explicit = self.config.get(f"{model}_checkpoint")
        if explicit:
            return Path(explicit).expanduser().resolve()
        root_override = self.config.get(f"{model}_artifact_root")
        mode_override = self.config.get(f"{model}_artifact_mode", self.mode)
        root = Path(root_override or self.artifact_root).expanduser().resolve()
        return root / str(mode_override) / stage_dir / filename

    def _validate_source_reports(self, m2_path: Path, m3_path: Path) -> None:
        m2_report_path = m2_path.parent / "m2_report.json"
        m3_report_path = m3_path.parent / "sen_report.json"
        try:
            m2_report = load_json_artifact(m2_report_path)["payload"]
            m3_report = load_json_artifact(m3_report_path)["payload"]
            m2_payload = _load_source_checkpoint(m2_path, source="M2")
            m3_payload = _load_source_checkpoint(m3_path, source="M3")
        except (OSError, KeyError, ValueError) as exc:
            raise FASTTrainingError(f"Cannot validate M2/M3 source reports: {exc}") from exc
        if m2_report.get("status") != "completed" or m3_report.get("status") != "completed":
            raise FASTTrainingError("M2 and M3 reports must both be completed")
        if m2_report.get("manifest_hash") != self.stage_manifests["m1_train"].manifest_hash:
            raise FASTTrainingError("M2 checkpoint was trained with a different M1 manifest")
        if m2_report.get("alignment_hash") != self.alignment_runner._alignment_hash:
            raise FASTTrainingError("M2 checkpoint uses a different M1 alignment artifact")
        if int(m2_report.get("num_states", -1)) != int(self.alignment_runner._state_count):
            raise FASTTrainingError("M2 output head differs from the current M1 tied-state map")
        if Path(str(m2_report.get("checkpoint", ""))).name != m2_path.name:
            raise FASTTrainingError("M2 report names a different checkpoint file")
        if m2_payload.get("data_hash") != m2_report.get("data_hash") or m2_payload.get("config_hash") != m2_report.get("config_hash"):
            raise FASTTrainingError("M2 checkpoint provenance disagrees with its completed report")
        if m3_report.get("manifest_hash") != self.stage_manifests["sen_train"].manifest_hash:
            raise FASTTrainingError("M3 checkpoint was trained with a different SEN training manifest")
        if m3_report.get("dev_manifest_hash") != self.stage_manifests["sen_dev"].manifest_hash:
            raise FASTTrainingError("M3 checkpoint uses a different SEN development manifest")
        expected_writers = int(
            self.config.get("sen", {}).get(
                "num_writers",
                max((sample.sen_writer_id for sample in self.samples.values()
                     if sample.sen_writer_id is not None), default=-1) + 1,
            )
        )
        if int(m3_report.get("num_writers", -1)) != expected_writers:
            raise FASTTrainingError("M3 writer head differs from the prepared SEN writer map")
        if Path(str(m3_report.get("best_checkpoint", ""))).name != m3_path.name:
            raise FASTTrainingError("M3 report names a different best checkpoint file")
        if m3_payload.get("data_hash") != m3_report.get("data_hash") or m3_payload.get("config_hash") != m3_report.get("config_hash"):
            raise FASTTrainingError("M3 checkpoint provenance disagrees with its completed report")

    def _make_trainer(self, model: FAST | None) -> FASTBatchTrainer:
        if model is None:
            raise FASTTrainingError("FAST source checkpoints have not been loaded")
        if not self._source_hashes:
            raise FASTTrainingError("FAST source checkpoint hashes are unavailable")
        return FASTBatchTrainer(
            model,
            device=str(self.config.get("device", "cpu")),
            learning_rate=float(self.fast_config.get("learning_rate", 0.001)),
            momentum=float(self.fast_config.get("momentum", 0.9)),
            weight_decay=float(self.fast_config.get("weight_decay", 0.5)),
            physical_batch_frames=int(self.fast_config.get("physical_batch_frames", 32)),
            gradient_clip_norm=float(self.fast_config.get("gradient_clip_norm", 5.0)),
            m2_hash=str(self._source_hashes["m2_hash"]),
            m3_hash=str(self._source_hashes["m3_hash"]),
            data_hash=self._data_hash,
            config_hash=self._config_hash,
            source_code_hash=self._source_code_hash,
            provenance={"device": str(self.config.get("device", "cpu")), "profile": self.mode},
        )

    def _training_batches(
        self,
        epoch: int,
    ) -> Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        labels_by_sample = self.alignment_runner._alignment_labels or {}
        sample_ids = list(self._train_ids)
        random.Random(int(self.config.get("seed", 42)) + epoch).shuffle(sample_ids)
        max_frames = int(self.budget.get("max_frames", -1))
        consumed_frames = 0
        failures: dict[str, str] = {}
        for sample_id in sample_ids:
            try:
                plan = self.frame_reader.read_frames(sample_id)
                labels = labels_by_sample[sample_id]
                if len(labels) != plan.sequence_length:
                    raise FASTTrainingError(f"alignment/frame count mismatch for {sample_id}")
                if labels.size and np.any((labels < 0) | (labels >= int(self.alignment_runner._state_count))):
                    raise FASTTrainingError(f"alignment contains invalid tied-state labels for {sample_id}")
                if max_frames >= 0 and consumed_frames + len(labels) > max_frames:
                    if consumed_frames == 0:
                        raise FASTTrainingError("max_frames budget is smaller than the first aligned line")
                    break
                consumed_frames += len(labels)
                yield (
                    np.asarray(plan.cnn_frames, dtype=np.float32)[None, ...],
                    np.asarray([plan.sequence_length], dtype=np.int64),
                    np.asarray(labels, dtype=np.int64)[None, ...],
                )
            except Exception as exc:
                failures[sample_id] = f"{type(exc).__name__}: {exc}"
        if failures:
            # Expose failed lines in a run-local diagnostic without silently shrinking the denominator.
            if self._run_dir is not None:
                write_json_artifact(self._run_dir / f"train_failures_epoch{epoch:02d}.json", failures)

    def _decode_dev(self, model: FAST, *, epoch_number: int) -> dict[str, Any]:
        manifest = self.stage_manifests["ocr_dev"]
        if not self._dev_ids:
            return {
                "status": "empty_dev_manifest",
                "manifest_hash": manifest.manifest_hash,
                "cer_percent": None,
                "prediction_count": 0,
            }
        model.eval()
        records: list[dict[str, Any]] = []
        failures: dict[str, str] = {}
        chunk_size = int(self.fast_config.get("physical_batch_frames", 32))
        assert self._run_dir is not None
        with torch.inference_mode():
            for sample_id in self._dev_ids:
                sample = self.samples[sample_id]
                try:
                    plan = self.frame_reader.read_frames(sample_id)
                    frames = torch.as_tensor(plan.cnn_frames[None, ...], dtype=torch.float32, device=self.config.get("device", "cpu"))
                    lengths = torch.tensor([plan.sequence_length], dtype=torch.long, device=frames.device)
                    valid_frames, style = model.encode_valid_style(frames, lengths)
                    logits = torch.cat([
                        model.recognize_valid_frames(valid_frames[start:start + chunk_size], style[start:start + chunk_size])
                        for start in range(0, len(valid_frames), chunk_size)
                    ], dim=0).cpu().numpy()
                    scores = cnn_logits_to_decoder_scores(
                        logits,
                        state_log_priors=self.alignment_runner._state_log_priors,
                    )
                    decoded = decode_free(
                        scores,
                        self.vocabulary.classes,
                        state_map=self.alignment_runner._state_map,
                        transition_parameters=self.alignment_runner._transition_parameters,
                    )
                    records.append({
                        "sample_id": sample_id,
                        "reference": sample.transcription,
                        "prediction": decoded.text,
                        "status": "decoded",
                        "frame_count": plan.sequence_length,
                    })
                except Exception as exc:
                    reason = f"{type(exc).__name__}: {exc}"
                    failures[sample_id] = reason
                    records.append({
                        "sample_id": sample_id,
                        "reference": sample.transcription,
                        "prediction": "",
                        "status": "failed",
                        "frame_count": 0,
                        "failure": reason,
                    })
        prediction_report = write_prediction_records(
            self._run_dir / f"dev_predictions_epoch{epoch_number:02d}.jsonl", records
        )
        return {
            "status": "completed",
            "eval_protocol": str(self.config.get("eval_protocol", "casia_dev")),
            "manifest_hash": manifest.manifest_hash,
            "decode_failures": len(failures),
            "failures": failures,
            **prediction_report,
        }

    def _latest_checkpoint(self) -> Path | None:
        if self._run_dir is None:
            self._prepare()
        assert self._run_dir is not None
        for name in ("E14_epoch2.pt", "E13_epoch1.pt"):
            candidate = self._run_dir / name
            if candidate.is_file():
                return candidate
        return None


def load_fast_initialization(
    m2_checkpoint: str | Path,
    m3_checkpoint: str | Path,
    *,
    fusion_strategy: str,
    tau: int,
    local_context: str,
    expected_num_writers: int = 1_836,
) -> tuple[FAST, dict[str, Any]]:
    """Strictly load the locked M2/M3 weights and return their content hashes."""
    m2_path = Path(m2_checkpoint).expanduser().resolve()
    m3_path = Path(m3_checkpoint).expanduser().resolve()
    m2_payload = _load_source_checkpoint(m2_path, source="M2")
    m3_payload = _load_source_checkpoint(m3_path, source="M3")
    num_states = m2_payload.get("num_states")
    num_writers = m3_payload.get("num_writers")
    if isinstance(num_states, bool) or not isinstance(num_states, int) or num_states <= 0:
        raise FASTTrainingError("M2 checkpoint has an invalid tied-state count")
    if isinstance(num_writers, bool) or not isinstance(num_writers, int) or num_writers <= 0:
        raise FASTTrainingError("M3 checkpoint has an invalid writer count")
    if num_writers != expected_num_writers:
        raise FASTTrainingError(
            f"M3 writer count {num_writers} does not match writer count {expected_num_writers}"
        )
    backbone = CNNPHMM(num_states=num_states)
    sen = SEN(num_writers=num_writers, hidden_size=200)
    try:
        backbone.load_state_dict(m2_payload["model_state_dict"], strict=True)
        sen.load_state_dict(m3_payload["model_state_dict"], strict=True)
    except (KeyError, RuntimeError, TypeError) as exc:
        raise FASTTrainingError(f"M2/M3 model weights are incompatible with FAST: {exc}") from exc
    model = FAST(
        backbone,
        sen,
        fusion_strategy=fusion_strategy,
        tau=tau,
        local_context=local_context,
    )
    hashes = {
        "m2_hash": _sha256_file(m2_path),
        "m3_hash": _sha256_file(m3_path),
        "m2_num_states": num_states,
        "m3_num_writers": num_writers,
        "m2_checkpoint": str(m2_path),
        "m3_checkpoint": str(m3_path),
    }
    return model, hashes


class FASTBatchTrainer:
    """Optimize SEN/fusion/adapters with frozen recognition weights.

    Each optimizer step consumes one complete logical line batch. Valid frames
    are encoded once by SEN and passed through the recognizer in bounded chunks;
    weighted per-chunk losses preserve the mean state CE over the complete line.
    """

    def __init__(
        self,
        model: FAST,
        *,
        device: str | torch.device = "cpu",
        learning_rate: float = 0.001,
        momentum: float = 0.9,
        weight_decay: float = 0.5,
        physical_batch_frames: int = 32,
        gradient_clip_norm: float = 5.0,
        m2_hash: str,
        m3_hash: str,
        data_hash: str,
        config_hash: str,
        source_code_hash: str = "",
        provenance: Mapping[str, Any] | None = None,
    ) -> None:
        if learning_rate <= 0 or momentum < 0 or weight_decay < 0:
            raise FASTTrainingError("FAST SGD settings are outside their valid ranges")
        if physical_batch_frames <= 0 or gradient_clip_norm <= 0:
            raise FASTTrainingError("FAST frame chunk and gradient clip must be positive")
        model.freeze_pretrained_modules()
        self.device = torch.device(device)
        self.model = model.to(self.device)
        parameters = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        if not parameters:
            raise FASTTrainingError("FAST has no trainable SEN/fusion/adapter parameters")
        self.optimizer = torch.optim.SGD(
            parameters,
            lr=float(learning_rate),
            momentum=float(momentum),
            weight_decay=float(weight_decay),
        )
        self.physical_batch_frames = int(physical_batch_frames)
        self.gradient_clip_norm = float(gradient_clip_norm)
        self.m2_hash = str(m2_hash)
        self.m3_hash = str(m3_hash)
        self.data_hash = str(data_hash)
        self.config_hash = str(config_hash)
        self.source_code_hash = str(source_code_hash)
        self.provenance = dict(provenance or {})
        self.epoch = 0
        self.optimizer_steps = 0
        self.valid_frames_seen = 0

    def train_batch(
        self,
        frames: np.ndarray | torch.Tensor,
        lengths: np.ndarray | torch.Tensor,
        targets: np.ndarray | torch.Tensor,
    ) -> dict[str, float | int]:
        """Update trainable FAST parameters from one padded batch of lines."""
        images = torch.as_tensor(frames, dtype=torch.float32, device=self.device)
        sequence_lengths = torch.as_tensor(lengths, dtype=torch.long, device=self.device)
        labels = torch.as_tensor(targets, dtype=torch.long, device=self.device)
        if images.ndim == 4:
            images = images.unsqueeze(0)
        if sequence_lengths.ndim == 0:
            sequence_lengths = sequence_lengths.unsqueeze(0)
        if labels.ndim == 1:
            labels = labels.unsqueeze(0)
        if images.ndim != 5 or tuple(images.shape[2:]) != (1, 48, 48):
            raise FASTTrainingError("line images must have shape [B,T,1,48,48]")
        if labels.shape != images.shape[:2] or sequence_lengths.shape != (images.shape[0],):
            raise FASTTrainingError("FAST line labels and sequence lengths do not align")
        mask = torch.arange(images.shape[1], device=self.device)[None, :] < sequence_lengths[:, None]
        valid_labels = labels[mask]
        if not len(valid_labels):
            raise FASTTrainingError("FAST training batch contains no valid frames")
        if bool(((valid_labels < 0) | (valid_labels >= self.model.backbone.num_states)).any()):
            raise FASTTrainingError("state target lies outside the M2 tied-state output range")
        if not bool(torch.isfinite(images).all()):
            raise FASTTrainingError("FAST frame batch contains non-finite image values")

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        valid_frames, valid_style = self.model.encode_valid_style(images, sequence_lengths)
        total = len(valid_labels)
        weighted_loss = 0.0
        chunk_count = (total + self.physical_batch_frames - 1) // self.physical_batch_frames
        for chunk_index, start in enumerate(range(0, total, self.physical_batch_frames)):
            end = min(total, start + self.physical_batch_frames)
            logits = self.model.recognize_valid_frames(valid_frames[start:end], valid_style[start:end])
            loss = F.cross_entropy(logits, valid_labels[start:end], reduction="mean")
            chunk_weight = (end - start) / total
            (loss * chunk_weight).backward(retain_graph=chunk_index + 1 < chunk_count)
            weighted_loss += float(loss.detach().cpu()) * chunk_weight
        trainable = [parameter for parameter in self.model.parameters() if parameter.requires_grad]
        grad_norm = torch.nn.utils.clip_grad_norm_(trainable, self.gradient_clip_norm)
        self.optimizer.step()
        self.optimizer_steps += 1
        self.valid_frames_seen += total
        return {
            "loss": weighted_loss,
            "valid_frames": total,
            "physical_chunks": chunk_count,
            "optimizer_steps": self.optimizer_steps,
            "gradient_norm_before_clip": float(grad_norm.detach().cpu()),
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
        }

    def train_epoch(
        self,
        batches: Iterable[tuple[np.ndarray | torch.Tensor, np.ndarray | torch.Tensor, np.ndarray | torch.Tensor]],
    ) -> dict[str, float | int]:
        losses: list[tuple[float, int]] = []
        for frames, lengths, targets in batches:
            report = self.train_batch(frames, lengths, targets)
            losses.append((float(report["loss"]), int(report["valid_frames"])))
        if not losses:
            raise FASTTrainingError("FAST epoch contained no aligned training lines")
        self.epoch += 1
        valid_frames = sum(count for _loss, count in losses)
        return {
            "epoch": self.epoch,
            "valid_frames": valid_frames,
            "mean_state_ce": sum(loss * count for loss, count in losses) / valid_frames,
            "optimizer_steps": self.optimizer_steps,
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
        }

    def save_checkpoint(self, path: str | Path) -> Path:
        """Atomically save the epoch model and optimizer with locked input hashes."""
        output = Path(path)
        if output.exists():
            raise FASTTrainingError(f"Refusing to overwrite immutable FAST checkpoint: {output}")
        payload = {
            "schema_version": 1,
            "stage": "fast_joint",
            "epoch": self.epoch,
            "optimizer_steps": self.optimizer_steps,
            "valid_frames_seen": self.valid_frames_seen,
            "m2_hash": self.m2_hash,
            "m3_hash": self.m3_hash,
            "data_hash": self.data_hash,
            "config_hash": self.config_hash,
            "source_code_hash": self.source_code_hash,
            "provenance": self.provenance,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "torch_rng_state": torch.get_rng_state(),
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        _atomic_torch_save(output, payload)
        return output

    def save_epoch_checkpoint(self, directory: str | Path) -> Path:
        """Commit the E13/E14 checkpoints at epochs one and two."""
        names = {1: "E13_epoch1.pt", 2: "E14_epoch2.pt"}
        name = names.get(self.epoch, f"FAST_epoch{self.epoch:02d}.pt")
        return self.save_checkpoint(Path(directory) / name)

    def load_checkpoint(self, path: str | Path) -> None:
        try:
            payload = torch.load(path, map_location=self.device, weights_only=False)
        except (OSError, RuntimeError, ValueError) as exc:
            raise FASTTrainingError(f"Cannot load FAST checkpoint {path}: {exc}") from exc
        if not isinstance(payload, dict) or payload.get("schema_version") != 1 or payload.get("stage") != "fast_joint":
            raise FASTTrainingError("Unsupported or malformed FAST checkpoint")
        for key, expected in (
            ("m2_hash", self.m2_hash),
            ("m3_hash", self.m3_hash),
            ("data_hash", self.data_hash),
            ("config_hash", self.config_hash),
            ("source_code_hash", self.source_code_hash),
        ):
            if payload.get(key) != expected:
                raise FASTTrainingError(
                    f"FAST checkpoint {key} mismatch: expected {expected!r}, found {payload.get(key)!r}"
                )
        if payload.get("provenance") != self.provenance:
            raise FASTTrainingError("FAST checkpoint runtime provenance does not match")
        try:
            self.model.load_state_dict(payload["model_state_dict"], strict=True)
            self.optimizer.load_state_dict(payload["optimizer_state_dict"])
            self.epoch = int(payload["epoch"])
            self.optimizer_steps = int(payload["optimizer_steps"])
            self.valid_frames_seen = int(payload["valid_frames_seen"])
            if min(self.epoch, self.optimizer_steps, self.valid_frames_seen) < 0:
                raise ValueError("FAST checkpoint counters cannot be negative")
            torch.set_rng_state(payload["torch_rng_state"].cpu())
            np.random.set_state(payload["numpy_rng_state"])
            random.setstate(payload["python_rng_state"])
            if payload.get("cuda_rng_state") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(payload["cuda_rng_state"])
        except (KeyError, TypeError, ValueError, RuntimeError) as exc:
            raise FASTTrainingError(f"Malformed FAST checkpoint state: {exc}") from exc
        self.model.freeze_pretrained_modules()


def _load_source_checkpoint(path: Path, *, source: str) -> dict[str, Any]:
    if not path.is_file():
        raise FASTTrainingError(f"{source} source checkpoint is missing: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise FASTTrainingError(f"Cannot load {source} source checkpoint {path}: {exc}") from exc
    if (
        not isinstance(payload, dict)
        or payload.get("schema_version") != 1
        or not isinstance(payload.get("model_state_dict"), dict)
    ):
        raise FASTTrainingError(f"Malformed {source} source checkpoint: {path}")
    return payload


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fast_source_code_hash() -> str:
    package_root = Path(__file__).resolve().parents[1]
    relative_files = (
        "models/fast.py",
        "models/cnn_phmm.py",
        "models/sen.py",
        "training/fast_runner.py",
        "training/fast_matrix.py",
        "training/cnn_runner.py",
        "hmm/decoder.py",
        "evaluation/predictions.py",
        "evaluation/reports.py",
    )
    return stable_fingerprint({
        relative: _sha256_file(package_root / relative)
        for relative in relative_files
    })


def _atomic_torch_save(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False
        ) as destination:
            temporary = Path(destination.name)
            torch.save(dict(payload), destination)
            destination.flush()
            os.fsync(destination.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _fast_resource_snapshot(artifact_root: Path, device: str | torch.device) -> dict[str, Any]:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    memory_unit = 1 if platform.system() == "Darwin" else 1024
    disk_root = artifact_root if artifact_root.exists() else artifact_root.parent
    try:
        disk_free: int | None = shutil.disk_usage(disk_root).free
    except OSError:
        disk_free = None
    return {
        "max_rss_bytes": int(usage.ru_maxrss * memory_unit),
        "free_disk_bytes": disk_free,
        "device": str(device),
        "gpu_memory_bytes": _gpu_memory(device),
    }


def _gpu_memory(device: str | torch.device) -> int | None:
    if not torch.cuda.is_available():
        return None
    selected = torch.device(device)
    if selected.type != "cuda":
        return None
    try:
        return int(torch.cuda.max_memory_allocated(selected))
    except (RuntimeError, ValueError):
        return None
