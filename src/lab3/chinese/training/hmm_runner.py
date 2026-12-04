"""Resumable M0/M1, alignment, and GMM-PHMM development stages."""

from __future__ import annotations

import hashlib
import json
import math
import os
import resource
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from lab3.chinese.artifacts import stable_fingerprint, write_json_artifact
from lab3.chinese.data.features import StreamingPCA, batch_directional_features
from lab3.chinese.data.manifest import Sample, StageManifest, Vocabulary
from lab3.chinese.data.readers import FeatureReader, FrameReader
from lab3.chinese.evaluation.cer import corpus_cer
from lab3.chinese.hmm.alignment import AlignmentError, viterbi_align
from lab3.chinese.hmm.decoder import DecoderError, decode_free
from lab3.chinese.hmm.em import (
    EMCheckpoint,
    EMError,
    TrainingSequence,
    embedded_baum_welch,
    initialize_diagonal_gmm,
    load_em_checkpoint,
    save_em_checkpoint,
)
from lab3.chinese.hmm.gmm import DiagonalGMM
from lab3.chinese.hmm.graph import GARBAGE_ROLES, GraphError, build_transcript_graph
from lab3.chinese.hmm.state_tying import (
    MergeResult,
    PositionTyingResult,
    SplitResult,
    StateTyingError,
    build_emission_state_map,
    initialize_tied_gmm,
    tie_position,
)
from lab3.chinese.hmm.statistics import accumulate_tying_statistics


class HMMStageError(RuntimeError):
    """Raised when a stage cannot safely consume its inputs or resume state."""


class _StageSequenceFactory:
    """Load HMM sequences with one bounded frame reader per worker thread."""

    def __init__(
        self,
        runner: "HMMStageRunner",
        stage: str,
        *,
        state_map: np.ndarray | None = None,
    ) -> None:
        self.runner = runner
        self.stage = stage
        self.state_map = state_map
        self.sample_ids = runner._prepare_stage_ids(stage)
        self.parallel_safe = runner.frame_reader is not None and runner.pca is not None
        self._local = threading.local()

    def __call__(self) -> Iterable[TrainingSequence]:
        for sample_id in self.sample_ids:
            sequence = self.load_sample(sample_id)
            if sequence is not None:
                yield sequence

    def load_sample(self, sample_id: str) -> TrainingSequence | None:
        runner = self.runner
        sample = runner.samples[sample_id]
        try:
            if threading.current_thread() is threading.main_thread():
                features, _ = runner._read_features(sample_id)
            else:
                feature_reader = self._thread_feature_reader()
                features, _ = feature_reader.read_features(sample_id)
                features = np.asarray(features, dtype=np.float32)
                if features.ndim != 2 or not len(features):
                    raise HMMStageError(f"Invalid feature rows for {sample_id}")
            return TrainingSequence(features, runner._graph(sample, state_map=self.state_map))
        except Exception as exc:
            with runner._rejected_lock:
                runner._rejected.setdefault(self.stage, {}).setdefault(
                    sample_id, f"{type(exc).__name__}: {exc}"
                )
            return None

    def _thread_feature_reader(self) -> FeatureReader:
        cached = getattr(self._local, "feature_reader", None)
        if cached is not None:
            return cached
        runner = self.runner
        base = runner.frame_reader
        if base is None or runner.pca is None:
            raise HMMStageError("Parallel sequence loading requires a FrameReader and fitted PCA")
        cache_root = base.member_cache.root.parent / "em_workers" / f"thread-{threading.get_ident()}"
        frame_reader = FrameReader(
            base.data_root,
            runner.samples,
            cache_root=cache_root,
            member_cache_bytes=base.member_cache.max_bytes,
            memory_cache_bytes=base.memory_cache_bytes // max(1, runner.num_workers),
            frame_options=base.frame_options,
        )
        cached = FeatureReader(frame_reader, runner.pca)
        self._local.feature_reader = cached
        return cached


class HMMStageRunner:
    """Run bounded, resumable M0/M1 and train-only alignment stages.

    The runner keeps sample metadata in memory but streams frame features for
    each pass. A checkpoint is committed after each EM iteration. The only
    supported fitting manifests are ``m0_train`` and ``m1_train``; development
    data is only read by ``dev_decode``.
    """

    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        samples: Sequence[Sample],
        vocabulary: Vocabulary | Sequence[str],
        stage_manifests: Mapping[str, StageManifest],
        frame_reader: FrameReader | None = None,
        feature_reader: Any | None = None,
        pca: StreamingPCA | None = None,
        artifact_root: str | Path | None = None,
        progress_callback: Callable[[Mapping[str, Any]], None] | None = None,
    ) -> None:
        self.config = dict(config)
        self.samples = {sample.sample_id: sample for sample in samples}
        self.stage_manifests = dict(stage_manifests)
        self.frame_reader = frame_reader
        self.feature_reader = feature_reader
        self.pca = pca
        root_value = artifact_root or self.config.get("artifact_root", "artifacts/chinese")
        self.artifact_root = Path(root_value).expanduser().resolve()
        self.run_root = self.artifact_root / str(self.config.get("mode", "unknown"))
        self.vocabulary = self._normalize_vocabulary(vocabulary)
        self.seed = int(self.config.get("seed", 42))
        self.workers_requested = int(self.config.get("num_workers", 1))
        self.num_workers = max(1, self.workers_requested)
        self._last_workers_used = self.num_workers
        self.progress_callback = progress_callback
        self.hmm_config = dict(self.config.get("hmm", {}))
        self.budget = dict(self.config.get("budget", {}))
        self._selected_ids: dict[str, tuple[str, ...]] = {}
        self._rejected: dict[str, dict[str, str]] = {}
        self._rejected_lock = threading.Lock()

    def run(self, stage: str | None = None) -> dict[str, Any]:
        """Dispatch a notebook stage: m0, m1, align, dev_decode, or all."""
        selected = (stage or str(self.config.get("stage", "all"))).strip().lower()
        if selected == "m0":
            return {"m0": self.run_m0()}
        if selected == "m1":
            return {"m1": self.run_m1()}
        if selected == "align":
            return {"align": self.align()}
        if selected == "dev_decode":
            return {"dev_decode": self.dev_decode()}
        if selected == "all":
            m0 = self.run_m0()
            if m0["status"] != "completed":
                return {"m0": m0, "status": "interrupted"}
            m1 = self.run_m1()
            if m1["status"] != "completed":
                return {"m0": m0, "m1": m1, "status": "interrupted"}
            return {
                "m0": m0,
                "m1": m1,
                "align": self.align(),
                "dev_decode": self.dev_decode(),
            }
        raise HMMStageError(f"Unsupported HMM stage {selected!r}")

    def run_m0(self) -> dict[str, Any]:
        """Fit untied GMM-HMM emissions and transitions from the M0 train split."""
        started = time.monotonic()
        manifest = self._manifest("m0_train", expected_role="train")
        self._validate_shared_ocr_training_manifests()
        pca = self._ensure_pca(manifest)
        sample_ids = self._prepare_stage_ids("m0_train")
        if not sample_ids:
            raise HMMStageError("M0 has no readable training samples within the configured budget")
        data_hash = stable_fingerprint({
            "manifest_hash": manifest.manifest_hash,
            "selected_sample_ids": sample_ids,
            "pca_fingerprint": pca.fingerprint,
        })
        config_hash = self._stage_config_hash("m0", data_hash, pca.fingerprint)
        stage_dir = self.run_root / "m0"
        checkpoint_path = stage_dir / "m0_checkpoint.npz"
        report_path = stage_dir / "m0_report.json"
        sequence_factory = self._sequence_factory("m0_train")
        num_states = len(self.vocabulary.classes) * 5 + len(GARBAGE_ROLES) * 5
        checkpoint = self._load_checkpoint(
            checkpoint_path,
            stage="M0",
            data_hash=data_hash,
            config_hash=config_hash,
        )
        if checkpoint is None:
            initialization = initialize_diagonal_gmm(
                sequence_factory,
                num_states=num_states,
                num_mixtures=1,
                variance_floor=float(self.hmm_config.get("variance_floor", 0.001)),
                progress_callback=lambda event: self._emit_progress({
                    **event, "stage": "M0",
                }) if self.progress_callback is not None else None,
            )
            checkpoint = EMCheckpoint(
                initialization.model, 0, (), data_hash, config_hash, None
            )
        checkpoint, occupancy, frame_count, status = self._continue_em(
            stage="M0",
            checkpoint=checkpoint,
            checkpoint_path=checkpoint_path,
            data_hash=data_hash,
            config_hash=config_hash,
            sequence_factory=sequence_factory,
            stage_dir=stage_dir,
            started=started,
        )
        report = self._em_report(
            stage="M0",
            status=status,
            checkpoint=checkpoint,
            occupancy=occupancy,
            frame_count=frame_count,
            stage_dir=stage_dir,
            sample_ids=sample_ids,
            started=started,
            data_hash=data_hash,
            config_hash=config_hash,
            pca_fingerprint=pca.fingerprint,
        )
        write_json_artifact(report_path, report)
        return report

    def run_m1(self) -> dict[str, Any]:
        """Fit five tied lexical positions, re-estimate the PHMM, and checkpoint."""
        started = time.monotonic()
        existing_m1_checkpoint = self.run_root / "m1" / "m1_checkpoint.npz"
        if existing_m1_checkpoint.exists() and self._resume_mode() == "off":
            raise HMMStageError(
                f"M1 checkpoint already exists at {existing_m1_checkpoint}; "
                "set resume='auto' or use a new artifact_root"
            )
        manifest = self._manifest("m1_train", expected_role="train")
        self._validate_shared_ocr_training_manifests()
        pca = self._ensure_pca(self._manifest("m0_train", expected_role="train"))
        sample_ids = self._prepare_stage_ids("m1_train")
        if not sample_ids:
            raise HMMStageError("M1 has no readable training samples within the configured budget")
        m0_data_hash, m0_config_hash = self._m0_hashes(pca)
        m0_checkpoint = self._load_required_checkpoint(
            self.run_root / "m0" / "m0_checkpoint.npz",
            stage="M0",
            data_hash=m0_data_hash,
            config_hash=m0_config_hash,
        )
        if m0_checkpoint.iteration < self._max_iterations():
            raise HMMStageError(
                f"M0 checkpoint has {m0_checkpoint.iteration} of {self._max_iterations()} requested iterations"
            )

        num_lexical = len(self.vocabulary.classes)
        num_garbage_states = len(GARBAGE_ROLES) * 5
        m1_dir = self.run_root / "m1"
        m1_dir.mkdir(parents=True, exist_ok=True)
        stats = self._load_or_accumulate_tying_stats(
            m0_checkpoint,
            self._sequence_factory("m0_train"),
            num_lexical_classes=num_lexical,
            num_garbage_states=num_garbage_states,
            stage_dir=m1_dir,
        )
        target = _target_lexical_leaves(num_lexical)
        pre_merge = min(num_lexical, int(math.ceil(1.10 * target)))
        position_results = self._load_or_tie_positions(
            stats,
            target_leaves=target,
            pre_merge_leaves=pre_merge,
            stage_dir=m1_dir,
        )
        state_map = build_emission_state_map(
            position_results,
            num_lexical_classes=num_lexical,
            num_positions=5,
            num_garbage_states=num_garbage_states,
        )
        state_map_hash = _array_hash(state_map)
        state_map_path = m1_dir / "state_map.npz"
        self._save_state_map(state_map_path, state_map, position_results, {
            "data_hash": manifest.manifest_hash,
            "m0_checkpoint_hash": _checkpoint_hash(m0_checkpoint),
            "state_map_hash": state_map_hash,
            "target_leaves": target,
            "pre_merge_leaves": pre_merge,
        })
        initial_model = initialize_tied_gmm(
            position_results,
            stats,
            m0_model=m0_checkpoint.model,
            num_lexical_classes=num_lexical,
            num_positions=5,
            num_garbage_states=num_garbage_states,
            variance_floor=float(self.hmm_config.get("variance_floor", 0.001)),
        )
        data_hash = stable_fingerprint({
            "manifest_hash": manifest.manifest_hash,
            "selected_sample_ids": sample_ids,
            "m0_checkpoint_hash": _checkpoint_hash(m0_checkpoint),
            "state_map_hash": state_map_hash,
            "pca_fingerprint": pca.fingerprint,
        })
        config_hash = self._stage_config_hash("m1", data_hash, pca.fingerprint, state_map_hash)
        checkpoint_path = m1_dir / "m1_checkpoint.npz"
        sequence_factory = self._sequence_factory("m1_train", state_map=state_map)
        checkpoint = self._load_checkpoint(
            checkpoint_path,
            stage="M1",
            data_hash=data_hash,
            config_hash=config_hash,
        )
        if checkpoint is None:
            checkpoint = EMCheckpoint(
                initial_model,
                0,
                (),
                data_hash,
                config_hash,
                m0_checkpoint.transition_parameters,
            )
        checkpoint, occupancy, frame_count, status = self._continue_em(
            stage="M1",
            checkpoint=checkpoint,
            checkpoint_path=checkpoint_path,
            data_hash=data_hash,
            config_hash=config_hash,
            sequence_factory=sequence_factory,
            stage_dir=m1_dir,
            started=started,
        )
        report = self._em_report(
            stage="M1",
            status=status,
            checkpoint=checkpoint,
            occupancy=occupancy,
            frame_count=frame_count,
            stage_dir=m1_dir,
            sample_ids=sample_ids,
            started=started,
            data_hash=data_hash,
            config_hash=config_hash,
            pca_fingerprint=pca.fingerprint,
        )
        report.update({
            "state_map_hash": state_map_hash,
            "state_map_size": int(len(state_map)),
            "num_tied_states": int(state_map.max()) + 1,
            "target_lexical_leaves_per_position": target,
            "pre_merge_lexical_leaves_per_position": pre_merge,
            "position_leaf_counts": [len(result.clusters) for result in position_results],
        })
        write_json_artifact(m1_dir / "m1_report.json", report)
        return report

    def align(self, *, shard_size: int = 256) -> dict[str, Any]:
        """Write M1 Viterbi labels as bounded NPZ shards and estimate priors."""
        if shard_size <= 0:
            raise HMMStageError("Alignment shard_size must be positive")
        started = time.monotonic()
        pca = self._ensure_pca(self._manifest("m0_train", expected_role="train"))
        m0_data_hash, m0_config_hash = self._m0_hashes(pca)
        m0_checkpoint = self._load_required_checkpoint(
            self.run_root / "m0" / "m0_checkpoint.npz",
            stage="M0",
            data_hash=m0_data_hash,
            config_hash=m0_config_hash,
        )
        m1_manifest = self._manifest("m1_train", expected_role="train")
        m1_ids = self._prepare_stage_ids("m1_train")
        target = _target_lexical_leaves(len(self.vocabulary.classes))
        pre_merge = min(len(self.vocabulary.classes), int(math.ceil(1.10 * target)))
        state_map = self._load_state_map(
            self.run_root / "m1" / "state_map.npz",
            data_hash=m1_manifest.manifest_hash,
            target_leaves=target,
            pre_merge_leaves=pre_merge,
            m0_checkpoint_hash=_checkpoint_hash(m0_checkpoint),
        )
        m0_data_hash, m0_config_hash = self._m0_hashes(pca)
        m1_data_hash = stable_fingerprint({
            "manifest_hash": m1_manifest.manifest_hash,
            "selected_sample_ids": m1_ids,
            "m0_checkpoint_hash": _checkpoint_hash(m0_checkpoint),
            "state_map_hash": _array_hash(state_map),
            "pca_fingerprint": pca.fingerprint,
        })
        m1_config_hash = self._stage_config_hash(
            "m1", m1_data_hash, pca.fingerprint, _array_hash(state_map)
        )
        m1_checkpoint = self._load_required_checkpoint(
            self.run_root / "m1" / "m1_checkpoint.npz",
            stage="M1",
            data_hash=m1_data_hash,
            config_hash=m1_config_hash,
        )
        if m1_checkpoint.iteration < self._max_iterations():
            raise HMMStageError(
                f"M1 checkpoint has {m1_checkpoint.iteration} of {self._max_iterations()} requested iterations"
            )
        stage_dir = self.run_root / "align"
        shard_dir = stage_dir / "shards"
        shard_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = stage_dir / "alignment_manifest.jsonl"
        temporary_manifest = manifest_path.with_name(f".{manifest_path.name}.tmp")
        records: list[dict[str, Any]] = []
        failures: dict[str, str] = {}
        occupancy = np.zeros(m1_checkpoint.model.num_states, dtype=np.int64)
        frame_count = 0
        aligned = 0
        shard_index = 0
        try:
            with temporary_manifest.open("w", encoding="utf-8", newline="\n") as manifest_out:
                for sample_id in m1_ids:
                    sample = self.samples[sample_id]
                    try:
                        features, frame_indices = self._read_features(sample_id)
                        graph = self._graph(sample, state_map=state_map)
                        graph = graph.with_transition_parameters(m1_checkpoint.transition_parameters)
                        scores = m1_checkpoint.model.log_prob(
                            features, state_ids=graph.emission_state_ids
                        )
                        result = viterbi_align(scores, graph)
                        labels = np.asarray(result.emission_state_ids, dtype=np.int32)
                        if len(labels) != len(frame_indices) or np.any(
                            (labels < 0) | (labels >= m1_checkpoint.model.num_states)
                        ):
                            raise AlignmentError("Alignment labels do not cover valid frames")
                        record = {
                            "sample_id": sample_id,
                            "reference": sample.transcription,
                            "status": "aligned",
                            "score": float(result.score),
                            "frames": int(len(labels)),
                            "frame_indices": list(frame_indices),
                            "labels": labels,
                        }
                        occupancy += np.bincount(
                            labels.astype(np.int64), minlength=len(occupancy)
                        )
                        frame_count += len(labels)
                        aligned += 1
                    except Exception as exc:  # Keep the failure in the denominator/report.
                        reason = f"{type(exc).__name__}: {exc}"
                        failures[sample_id] = reason
                        record = {
                            "sample_id": sample_id,
                            "reference": sample.transcription,
                            "status": "failed",
                            "reason": reason,
                            "score": None,
                            "frames": 0,
                            "frame_indices": [],
                            "labels": np.empty(0, dtype=np.int32),
                        }
                    records.append(record)
                    manifest_out.write(json.dumps({key: value for key, value in record.items() if key != "labels"}, ensure_ascii=False, sort_keys=True) + "\n")
                    if len(records) >= shard_size:
                        self._write_alignment_shard(shard_dir, shard_index, records)
                        shard_index += 1
                        records = []
                if records:
                    self._write_alignment_shard(shard_dir, shard_index, records)
                manifest_out.flush()
                os.fsync(manifest_out.fileno())
            os.replace(temporary_manifest, manifest_path)
        finally:
            temporary_manifest.unlink(missing_ok=True)

        smoothing = float(self.hmm_config.get("state_prior_smoothing", 1e-8))
        if frame_count:
            probabilities = occupancy.astype(np.float64) + smoothing
            probabilities /= probabilities.sum()
            log_priors = np.log(probabilities)
            status = "completed"
        else:
            log_priors = np.full(len(occupancy), -np.inf, dtype=np.float64)
            status = "no_valid_alignments"
        _atomic_npz(
            stage_dir / "state_priors.npz",
            occupancy=occupancy,
            log_priors=log_priors,
            m1_checkpoint_hash=np.asarray(_checkpoint_hash(m1_checkpoint)),
        )
        elapsed = time.monotonic() - started
        report = {
            "stage": "align",
            "status": status,
            "manifest_hash": m1_manifest.manifest_hash,
            "selected_samples": len(m1_ids),
            "aligned_samples": aligned,
            "failed_samples": len(failures),
            "alignment_failure_rate": (len(failures) / len(m1_ids)) if m1_ids else 0.0,
            "frame_count": frame_count,
            "state_count": int(len(occupancy)),
            "zero_occupancy_states": int(np.count_nonzero(occupancy == 0)),
            "state_occupancy": _occupancy_summary(occupancy),
            "garbage_occupancy": self._garbage_occupancy(
                occupancy,
                lexical_state_count=len(occupancy) - len(GARBAGE_ROLES) * 5,
            ),
            "failures": failures,
            "shard_size": shard_size,
            "shard_count": shard_index,
            "alignment_manifest": str(manifest_path),
            "state_priors": str(stage_dir / "state_priors.npz"),
            "elapsed_seconds": elapsed,
            "resources": _resource_snapshot(self.artifact_root),
        }
        write_json_artifact(stage_dir / "alignment_report.json", report)
        return report

    def dev_decode(self) -> dict[str, Any]:
        """Decode the fixed OCR-dev manifest and report corpus character error."""
        started = time.monotonic()
        pca = self._ensure_pca(self._manifest("m0_train", expected_role="train"))
        m0_data_hash, m0_config_hash = self._m0_hashes(pca)
        m0_checkpoint = self._load_required_checkpoint(
            self.run_root / "m0" / "m0_checkpoint.npz",
            stage="M0",
            data_hash=m0_data_hash,
            config_hash=m0_config_hash,
        )
        dev_manifest = self._manifest("ocr_dev", expected_role="dev")
        dev_ids = self._prepare_stage_ids("ocr_dev")
        m1_manifest = self._manifest("m1_train", expected_role="train")
        target = _target_lexical_leaves(len(self.vocabulary.classes))
        pre_merge = min(len(self.vocabulary.classes), int(math.ceil(1.10 * target)))
        state_map = self._load_state_map(
            self.run_root / "m1" / "state_map.npz",
            data_hash=m1_manifest.manifest_hash,
            target_leaves=target,
            pre_merge_leaves=pre_merge,
            m0_checkpoint_hash=_checkpoint_hash(m0_checkpoint),
        )
        m1_data_hash = stable_fingerprint({
            "manifest_hash": m1_manifest.manifest_hash,
            "selected_sample_ids": self._prepare_stage_ids("m1_train"),
            "m0_checkpoint_hash": _checkpoint_hash(m0_checkpoint),
            "state_map_hash": _array_hash(state_map),
            "pca_fingerprint": pca.fingerprint,
        })
        m1_config_hash = self._stage_config_hash(
            "m1", m1_data_hash, pca.fingerprint, _array_hash(state_map)
        )
        m1_checkpoint = self._load_required_checkpoint(
            self.run_root / "m1" / "m1_checkpoint.npz",
            stage="M1",
            data_hash=m1_data_hash,
            config_hash=m1_config_hash,
        )
        if m1_checkpoint.iteration < self._max_iterations():
            raise HMMStageError("M1 training is incomplete; finish or resume it before decoding")

        stage_dir = self.run_root / "dev_decode"
        stage_dir.mkdir(parents=True, exist_ok=True)
        predictions_path = stage_dir / "predictions.jsonl"
        temporary = predictions_path.with_name(f".{predictions_path.name}.tmp")
        pairs: list[tuple[str, str]] = []
        failures: dict[str, str] = {}
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as output:
                for sample_id in dev_ids:
                    sample = self.samples[sample_id]
                    try:
                        features, frame_indices = self._read_features(sample_id)
                        scores = m1_checkpoint.model.log_prob(features)
                        decoded = decode_free(
                            scores,
                            self.vocabulary.classes,
                            state_map=state_map,
                            transition_parameters=m1_checkpoint.transition_parameters,
                        )
                        prediction = decoded.text
                        status = "decoded"
                    except Exception as exc:
                        prediction = ""
                        status = "failed"
                        failures[sample_id] = f"{type(exc).__name__}: {exc}"
                        frame_indices = ()
                    pairs.append((sample.transcription, prediction))
                    output.write(json.dumps({
                        "sample_id": sample_id,
                        "reference": sample.transcription,
                        "prediction": prediction,
                        "status": status,
                        "frame_count": len(frame_indices),
                        "failure": failures.get(sample_id),
                    }, ensure_ascii=False, sort_keys=True) + "\n")
                output.flush()
                os.fsync(output.fileno())
            os.replace(temporary, predictions_path)
        finally:
            temporary.unlink(missing_ok=True)
        cer = corpus_cer(pairs)
        report = {
            "stage": "dev_decode",
            "status": "completed" if dev_ids else "empty_dev_manifest",
            "eval_protocol": str(self.config.get("eval_protocol", "casia_dev")),
            "manifest_hash": dev_manifest.manifest_hash,
            "selected_samples": len(dev_ids),
            "decode_failures": len(failures),
            "failures": failures,
            "substitutions": cer.substitutions,
            "deletions": cer.deletions,
            "insertions": cer.insertions,
            "reference_characters": cer.reference_length,
            "cer_percent": cer.percentage if dev_ids else None,
            "predictions": str(predictions_path),
            "elapsed_seconds": time.monotonic() - started,
            "resources": _resource_snapshot(self.artifact_root),
        }
        write_json_artifact(stage_dir / "dev_decode_report.json", report)
        return report

    def _continue_em(
        self,
        *,
        stage: str,
        checkpoint: EMCheckpoint,
        checkpoint_path: Path,
        data_hash: str,
        config_hash: str,
        sequence_factory: Any,
        stage_dir: Path,
        started: float,
    ) -> tuple[EMCheckpoint, np.ndarray, int, str]:
        target_iterations = self._max_iterations()
        occupancy_path = stage_dir / f"{stage.lower()}_occupancy.npz"
        occupancy: np.ndarray | None = None
        frame_count = 0
        status = "completed"
        while checkpoint.iteration < target_iterations:
            iteration = checkpoint.iteration + 1
            target_mixtures = self._target_mixtures(iteration)

            def report_progress(event: Mapping[str, Any]) -> None:
                if self.progress_callback is None:
                    return
                self.progress_callback({
                    **event,
                    "stage": stage,
                    "iteration": iteration,
                    "target_iterations": target_iterations,
                    "elapsed_seconds": time.monotonic() - started,
                })

            try:
                result = embedded_baum_welch(
                    checkpoint.model,
                    sequence_factory,
                    max_iterations=1,
                    variance_floor=float(self.hmm_config.get("variance_floor", 0.001)),
                    min_component_occupancy=float(self.hmm_config.get("min_component_occupancy", 3.0)),
                    target_mixtures=target_mixtures,
                    split_occupancy=float(self.hmm_config.get("split_occupancy", 6.0)),
                    split_child_occupancy=float(self.hmm_config.get("split_child_occupancy", 3.0)),
                    initial_transition_parameters=checkpoint.transition_parameters,
                    prior_log_likelihoods=checkpoint.log_likelihoods,
                    num_workers=self.num_workers,
                    progress_callback=report_progress if self.progress_callback is not None else None,
                )
            except EMError as exc:
                raise HMMStageError(f"{stage} EM iteration {checkpoint.iteration + 1} failed: {exc}") from exc
            checkpoint = EMCheckpoint(
                result.model,
                result.iteration,
                result.log_likelihoods,
                data_hash,
                config_hash,
                result.transition_parameters,
            )
            self._last_workers_used = result.workers_used
            # Commit checkpoint first; an absent/mismatched occupancy can be recomputed.
            save_em_checkpoint(checkpoint_path, checkpoint)
            occupancy = result.state_occupancy.copy()
            _atomic_npz(
                occupancy_path,
                state_occupancy=result.state_occupancy,
                component_occupancy=result.component_occupancy,
                iteration=np.asarray(result.iteration, dtype=np.int64),
                frame_count=np.asarray(result.frame_count, dtype=np.int64),
            )
            frame_count = result.frame_count
            if time.monotonic() - started >= self._max_session_seconds():
                if checkpoint.iteration < target_iterations:
                    status = "interrupted"
                    break
        if occupancy is None and occupancy_path.is_file():
            try:
                with np.load(occupancy_path, allow_pickle=False) as archive:
                    if int(archive["iteration"]) == checkpoint.iteration:
                        occupancy = np.asarray(archive["state_occupancy"], dtype=np.float64)
                        frame_count = int(archive["frame_count"])
            except (OSError, ValueError, KeyError):
                occupancy = None
        if occupancy is None:
            occupancy, frame_count = self._recompute_state_occupancy(checkpoint.model, sequence_factory, checkpoint.transition_parameters)
        return checkpoint, occupancy, frame_count, status

    def _emit_progress(self, event: Mapping[str, Any]) -> None:
        if self.progress_callback is not None:
            self.progress_callback(event)

    def _recompute_state_occupancy(
        self,
        model: DiagonalGMM,
        sequence_factory: Any,
        transitions: np.ndarray | None,
    ) -> tuple[np.ndarray, int]:
        from lab3.chinese.hmm.gmm import forward_backward

        occupancy = np.zeros(model.num_states, dtype=np.float64)
        frame_count = 0
        for sequence in sequence_factory():
            graph = sequence.graph if transitions is None else sequence.graph.with_transition_parameters(transitions)
            scores = model.log_prob(sequence.features, state_ids=graph.emission_state_ids)
            result = forward_backward(scores, graph.transition_log_probs, graph.initial_log_probs, graph.final_log_probs)
            np.add.at(occupancy, graph.emission_state_ids, result.posterior.sum(axis=0))
            frame_count += len(sequence.features)
        return occupancy, frame_count

    def _em_report(
        self,
        *,
        stage: str,
        status: str,
        checkpoint: EMCheckpoint,
        occupancy: np.ndarray,
        frame_count: int,
        stage_dir: Path,
        sample_ids: tuple[str, ...],
        started: float,
        data_hash: str,
        config_hash: str,
        pca_fingerprint: str,
    ) -> dict[str, Any]:
        component_counts = np.count_nonzero(checkpoint.model.weights > 0, axis=1)
        return {
            "stage": stage.lower(),
            "status": status,
            "mode": self.config.get("mode", "unknown"),
            "scope": self.config.get("scope", "core"),
            "manifest_hash": data_hash,
            "config_hash": config_hash,
            "pca_fingerprint": pca_fingerprint,
            "selected_samples": len(sample_ids),
            "rejected_samples": self._rejected.get(stage.lower(), {}),
            "iteration": checkpoint.iteration,
            "target_iterations": self._max_iterations(),
            "workers_requested": self.workers_requested,
            "workers_used": self._last_workers_used,
            "num_states": checkpoint.model.num_states,
            "feature_dimension": checkpoint.model.dimension,
            "frame_count": int(frame_count),
            "max_mixtures_axis": checkpoint.model.num_mixtures,
            "active_mixture_counts": _occupancy_summary(component_counts),
            "log_likelihood_per_frame": list(checkpoint.log_likelihoods),
            "state_occupancy": _occupancy_summary(occupancy),
            "zero_occupancy_states": int(np.count_nonzero(occupancy <= 0)),
            "garbage_occupancy": self._garbage_occupancy(
                occupancy,
                lexical_state_count=(
                    len(self.vocabulary.classes) * 5
                    if stage == "M0"
                    else checkpoint.model.num_states - len(GARBAGE_ROLES) * 5
                ),
            ),
            "transition_state_count": int(len(checkpoint.transition_parameters)) if checkpoint.transition_parameters is not None else 0,
            "checkpoint": str(stage_dir / f"{stage.lower()}_checkpoint.npz"),
            "elapsed_seconds": time.monotonic() - started,
            "resources": _resource_snapshot(self.artifact_root),
        }

    def _load_or_accumulate_tying_stats(
        self,
        m0_checkpoint: EMCheckpoint,
        sequence_factory: Any,
        *,
        num_lexical_classes: int,
        num_garbage_states: int,
        stage_dir: Path,
    ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...]:
        cache_dir = stage_dir / "tying_stats"
        cache_dir.mkdir(parents=True, exist_ok=True)
        expected = {
            "m0_checkpoint_hash": _checkpoint_hash(m0_checkpoint),
            "num_lexical_classes": num_lexical_classes,
            "dimension": m0_checkpoint.model.dimension,
            "positions": 5,
        }
        cached = [self._load_stats_shard(cache_dir / f"position_{p}.npz", expected) for p in range(5)]
        if all(item is not None for item in cached):
            return tuple(item for item in cached if item is not None)
        try:
            shards = accumulate_tying_statistics(
                m0_checkpoint.model,
                sequence_factory,
                num_lexical_classes=num_lexical_classes,
                num_positions=5,
                transition_parameters=m0_checkpoint.transition_parameters,
            )
        except StateTyingError as exc:
            raise HMMStageError(f"Cannot accumulate state-tying statistics: {exc}") from exc
        packed: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for position, shard in enumerate(shards):
            values = (shard.occupancy, shard.first_moment, shard.second_moment)
            self._save_stats_shard(cache_dir / f"position_{position}.npz", values, expected)
            packed.append(tuple(np.asarray(value, dtype=np.float64) for value in values))
        return tuple(packed)

    def _load_or_tie_positions(
        self,
        stats: tuple[tuple[np.ndarray, np.ndarray, np.ndarray], ...],
        *,
        target_leaves: int,
        pre_merge_leaves: int,
        stage_dir: Path,
    ) -> tuple[PositionTyingResult, ...]:
        cache_path = stage_dir / "position_tying.npz"
        config_hash = stable_fingerprint({
            "target_leaves": target_leaves,
            "pre_merge_leaves": pre_merge_leaves,
            "seed": self.seed,
            "chunk_pairs": int(self.hmm_config.get("state_tying_chunk_pairs", 4096)),
            "stats_hashes": [_stats_hash(item) for item in stats],
        })
        if cache_path.is_file() and self._resume_mode() != "off":
            try:
                with np.load(cache_path, allow_pickle=False) as archive:
                    metadata = json.loads(archive["metadata"].tobytes().decode("utf-8"))
                    if metadata.get("config_hash") == config_hash:
                        maps = [np.asarray(archive[f"class_map_{position}"], dtype=np.int64) for position in range(5)]
                        clusters = [
                            tuple(
                                tuple(np.flatnonzero(class_map == cluster_id).astype(int).tolist())
                                for cluster_id in range(target_leaves)
                            )
                            for class_map in maps
                        ]
                        return tuple(
                            PositionTyingResult(
                                position,
                                maps[position],
                                clusters[position],
                                SplitResult(clusters[position], ()),
                                MergeResult(clusters[position], (), 0),
                            )
                            for position in range(5)
                        )
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                pass

        results: list[PositionTyingResult] = []
        for position in range(5):
            try:
                result = tie_position(
                    stats[position],
                    position=position,
                    target_leaves=target_leaves,
                    pre_merge_leaves=pre_merge_leaves,
                    seed=self.seed,
                    covariance_floor=float(self.hmm_config.get("state_tying_covariance_floor", 1e-3)),
                    merge_block_size=int(self.hmm_config.get("state_tying_chunk_pairs", 4096)),
                )
            except StateTyingError as exc:
                raise HMMStageError(f"State tying failed at position {position}: {exc}") from exc
            results.append(result)
        arrays = {f"class_map_{position}": result.class_to_cluster for position, result in enumerate(results)}
        arrays["metadata"] = np.frombuffer(json.dumps({"config_hash": config_hash}, sort_keys=True).encode("utf-8"), dtype=np.uint8)
        _atomic_npz(cache_path, **arrays)
        report = {
            "target_leaves": target_leaves,
            "pre_merge_leaves": pre_merge_leaves,
            "positions": [
                {
                    "position": item.position,
                    "leaf_count": len(item.clusters),
                    "clusters": [list(cluster) for cluster in item.clusters],
                    "split_questions": [
                        {"parent": list(question.parent), "children": [list(child) for child in question.children], "gain": question.gain}
                        for question in item.split.questions
                    ],
                    "merge_decisions": [
                        {"left": list(merge.left), "right": list(merge.right), "merged": list(merge.merged), "cost": merge.cost}
                        for merge in item.merge.merges
                    ],
                }
                for item in results
            ],
        }
        write_json_artifact(stage_dir / "state_tying_report.json", report)
        return tuple(results)

    def _save_state_map(
        self,
        path: Path,
        state_map: np.ndarray,
        results: Sequence[PositionTyingResult],
        metadata: Mapping[str, Any],
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        current_metadata = {**metadata, "schema_version": 1}
        if path.is_file() and self._resume_mode() != "off":
            try:
                with np.load(path, allow_pickle=False) as archive:
                    saved_metadata = json.loads(archive["metadata"].tobytes().decode("utf-8"))
                    saved_map = np.asarray(archive["state_map"], dtype=np.int64)
                    if saved_metadata == current_metadata and np.array_equal(saved_map, state_map):
                        return
            except (OSError, ValueError, KeyError, json.JSONDecodeError):
                pass
        arrays: dict[str, np.ndarray] = {"state_map": np.asarray(state_map, dtype=np.int64)}
        arrays.update({f"class_map_{item.position}": item.class_to_cluster for item in results})
        arrays["metadata"] = np.frombuffer(json.dumps(current_metadata, sort_keys=True).encode("utf-8"), dtype=np.uint8)
        _atomic_npz(path, **arrays)

    def _load_state_map(
        self,
        path: Path,
        *,
        data_hash: str,
        target_leaves: int,
        pre_merge_leaves: int,
        m0_checkpoint_hash: str,
    ) -> np.ndarray:
        expected = {
            "data_hash": data_hash,
            "m0_checkpoint_hash": m0_checkpoint_hash,
            "target_leaves": target_leaves,
            "pre_merge_leaves": pre_merge_leaves,
            "state_map_hash": None,
            "schema_version": 1,
        }
        try:
            with np.load(path, allow_pickle=False) as archive:
                metadata = json.loads(archive["metadata"].tobytes().decode("utf-8"))
                state_map = np.asarray(archive["state_map"], dtype=np.int64)
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise HMMStageError(f"Cannot read M1 state-map artifact {path}: {exc}") from exc
        for key, value in expected.items():
            if value is not None and metadata.get(key) != value:
                raise HMMStageError(f"M1 state-map {key} mismatch: expected {value!r}, found {metadata.get(key)!r}")
        if metadata.get("state_map_hash") != _array_hash(state_map):
            raise HMMStageError("M1 state-map checksum mismatch")
        return state_map

    def _save_stats_shard(
        self,
        path: Path,
        arrays: tuple[np.ndarray, np.ndarray, np.ndarray],
        metadata: Mapping[str, Any],
    ) -> None:
        payload: dict[str, np.ndarray] = {
            "occupancy": arrays[0],
            "first_moment": arrays[1],
            "second_moment": arrays[2],
            "metadata": np.frombuffer(json.dumps(dict(metadata), sort_keys=True).encode("utf-8"), dtype=np.uint8),
        }
        _atomic_npz(path, **payload)

    def _load_stats_shard(
        self,
        path: Path,
        expected: Mapping[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        if not path.is_file() or self._resume_mode() == "off":
            return None
        try:
            with np.load(path, allow_pickle=False) as archive:
                metadata = json.loads(archive["metadata"].tobytes().decode("utf-8"))
                if metadata != dict(expected):
                    return None
                return tuple(
                    np.asarray(archive[key], dtype=np.float64)
                    for key in ("occupancy", "first_moment", "second_moment")
                )  # type: ignore[return-value]
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            return None

    def _load_checkpoint(
        self,
        path: Path,
        *,
        stage: str,
        data_hash: str,
        config_hash: str,
    ) -> EMCheckpoint | None:
        if not path.exists():
            return None
        mode = self._resume_mode()
        if mode == "off":
            raise HMMStageError(
                f"{stage} checkpoint already exists at {path}; set resume='auto' or use a new artifact_root"
            )
        checkpoint_path = Path(mode).expanduser() if mode not in {"auto", "off"} else path
        if not checkpoint_path.is_file():
            raise HMMStageError(f"Requested {stage} resume checkpoint does not exist: {checkpoint_path}")
        try:
            return load_em_checkpoint(
                checkpoint_path,
                expected_data_hash=data_hash,
                expected_config_hash=config_hash,
            )
        except EMError as exc:
            raise HMMStageError(f"Cannot resume {stage}: {exc}") from exc

    def _load_required_checkpoint(
        self,
        path: Path,
        *,
        stage: str,
        data_hash: str,
        config_hash: str,
    ) -> EMCheckpoint:
        if not path.is_file():
            raise HMMStageError(f"Required {stage} checkpoint is missing: {path}")
        try:
            return load_em_checkpoint(path, expected_data_hash=data_hash, expected_config_hash=config_hash)
        except EMError as exc:
            raise HMMStageError(f"Required {stage} checkpoint is incompatible: {exc}") from exc

    def _ensure_pca(self, manifest: StageManifest) -> StreamingPCA:
        if manifest.split_role != "train":
            raise HMMStageError("PCA may only be fitted or loaded for a training manifest")
        pca_path = self.run_root / "m0" / "pca.npz"
        if self.pca is not None:
            if self.pca.fit_manifest_hash != manifest.manifest_hash:
                raise HMMStageError("In-memory PCA was fitted on a different manifest")
            self._save_pca(pca_path, self.pca)
            return self.pca
        if pca_path.is_file():
            self.pca = self._load_pca(pca_path, expected_manifest_hash=manifest.manifest_hash)
        else:
            if self.frame_reader is None:
                raise HMMStageError("PCA is missing and a FrameReader is required to fit it")
            sample_ids = self._prepare_stage_ids("m0_train")

            def pca_batches() -> Iterable[np.ndarray]:
                if self.progress_callback is not None:
                    self._emit_progress({
                        "phase": "pca", "event": "start", "stage": "M0",
                        "samples_completed": 0, "samples_total": len(sample_ids),
                        "workers": 1,
                    })
                started = time.monotonic()
                last_report = started
                for index, sample_id in enumerate(sample_ids, start=1):
                    yield batch_directional_features(
                        self.frame_reader.read_frames(sample_id).gmm_frames
                    )
                    now = time.monotonic()
                    if self.progress_callback is not None and now - last_report >= 1.0:
                        self._emit_progress({
                            "phase": "pca", "event": "update", "stage": "M0",
                            "samples_completed": index, "samples_total": len(sample_ids),
                            "workers": 1,
                        })
                        last_report = now
                if self.progress_callback is not None:
                    self._emit_progress({
                        "phase": "pca", "event": "complete", "stage": "M0",
                        "samples_completed": len(sample_ids), "samples_total": len(sample_ids),
                        "workers": 1,
                    })

            try:
                self.pca = StreamingPCA.fit(
                    pca_batches(),
                    n_components=50,
                    fit_manifest_hash=manifest.manifest_hash,
                    fit_split_role=manifest.split_role,
                )
            except ValueError as exc:
                raise HMMStageError(f"Cannot fit training PCA: {exc}") from exc
            self._save_pca(pca_path, self.pca)
        if self.feature_reader is None:
            if self.frame_reader is None:
                raise HMMStageError("FeatureReader requires the source FrameReader")
            self.feature_reader = FeatureReader(self.frame_reader, self.pca)
        return self.pca

    def _save_pca(self, path: Path, pca: StreamingPCA) -> None:
        metadata = {
            "fit_manifest_hash": pca.fit_manifest_hash,
            "fingerprint": pca.fingerprint,
            "n_samples": pca.n_samples,
        }
        if path.is_file() and self._resume_mode() != "off":
            try:
                current = self._load_pca(path, expected_manifest_hash=pca.fit_manifest_hash)
                if current.fingerprint == pca.fingerprint:
                    return
            except HMMStageError:
                pass
        _atomic_npz(
            path,
            mean=pca.mean,
            components=pca.components,
            eigenvalues=pca.eigenvalues,
            metadata=np.frombuffer(json.dumps(metadata, sort_keys=True).encode("utf-8"), dtype=np.uint8),
        )

    def _load_pca(self, path: Path, *, expected_manifest_hash: str) -> StreamingPCA:
        try:
            with np.load(path, allow_pickle=False) as archive:
                mean = np.asarray(archive["mean"], dtype=np.float32)
                components = np.asarray(archive["components"], dtype=np.float32)
                eigenvalues = np.asarray(archive["eigenvalues"], dtype=np.float32)
                metadata = json.loads(archive["metadata"].tobytes().decode("utf-8"))
        except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
            raise HMMStageError(f"Cannot load PCA artifact {path}: {exc}") from exc
        if metadata.get("fit_manifest_hash") != expected_manifest_hash:
            raise HMMStageError("PCA artifact was fitted on a different training manifest")
        fingerprint = _pca_fingerprint(mean, components, eigenvalues, int(metadata["n_samples"]), expected_manifest_hash)
        if fingerprint != metadata.get("fingerprint"):
            raise HMMStageError("PCA artifact fingerprint mismatch")
        return StreamingPCA(mean, components, eigenvalues, int(metadata["n_samples"]), expected_manifest_hash, fingerprint)

    def _prepare_stage_ids(self, stage: str) -> tuple[str, ...]:
        if stage in self._selected_ids:
            return self._selected_ids[stage]
        manifest = self._manifest(stage, expected_role="dev" if stage == "ocr_dev" else "train")
        candidates = self._budgeted_manifest_ids(manifest)
        frame_limit = int(self.budget.get("max_frames", -1))
        total_frames = 0
        selected: list[str] = []
        rejected: dict[str, str] = {}
        if self.progress_callback is not None:
            self._emit_progress({
                "phase": "prepare_ids", "event": "start", "stage": stage,
                "samples_completed": 0, "samples_total": len(candidates),
                "workers": 1,
            })
        started = time.monotonic()
        last_report = started
        for index, sample_id in enumerate(candidates, start=1):
            sample = self.samples[sample_id]
            try:
                if self.frame_reader is not None:
                    plan = self.frame_reader.read_frames(sample_id)
                    frame_count = int(plan.sequence_length)
                elif self.feature_reader is not None:
                    features, _ = self.feature_reader.read_features(sample_id)
                    frame_count = len(features)
                else:
                    raise HMMStageError("A FrameReader or FeatureReader is required")
                if frame_count <= 0:
                    raise HMMStageError("sample has no valid frames")
                if frame_limit >= 0 and total_frames + frame_count > frame_limit:
                    rejected[sample_id] = "max_frames budget exceeded"
                    continue
                if sample.data_level == "character" and len(sample.transcription) != 1:
                    raise HMMStageError("GNT training samples must have exactly one transcript character")
                selected.append(sample_id)
                total_frames += frame_count
            except Exception as exc:
                rejected[sample_id] = f"{type(exc).__name__}: {exc}"
            now = time.monotonic()
            if self.progress_callback is not None and now - last_report >= 1.0:
                self._emit_progress({
                    "phase": "prepare_ids", "event": "update", "stage": stage,
                    "samples_completed": index, "samples_total": len(candidates),
                    "workers": 1,
                })
                last_report = now
        self._selected_ids[stage] = tuple(selected)
        self._rejected[stage] = rejected
        if self.progress_callback is not None:
            self._emit_progress({
                "phase": "prepare_ids", "event": "complete", "stage": stage,
                "samples_completed": len(candidates), "samples_total": len(candidates),
                "workers": 1,
            })
        return self._selected_ids[stage]

    def _budgeted_manifest_ids(self, manifest: StageManifest) -> tuple[str, ...]:
        available = [
            sample_id for sample_id in manifest.sample_ids
            if sample_id in self.samples and self.samples[sample_id].status == "ok"
        ]
        by_level = {
            level: [sample_id for sample_id in available if self.samples[sample_id].data_level == level]
            for level in ("line", "character")
        }
        ordered: list[str] = []
        index = 0
        while any(index < len(by_level[level]) for level in by_level):
            for level in ("line", "character"):
                if index < len(by_level[level]):
                    ordered.append(by_level[level][index])
            index += 1
        max_samples = int(self.budget.get("max_samples", -1))
        max_lines = int(self.budget.get("max_lines", -1))
        output: list[str] = []
        line_count = 0
        for sample_id in ordered:
            level = self.samples[sample_id].data_level
            if level == "line" and max_lines >= 0 and line_count >= max_lines:
                continue
            output.append(sample_id)
            line_count += int(level == "line")
            if max_samples >= 0 and len(output) >= max_samples:
                break
        return tuple(output)

    def _sequence_factory(self, stage: str, *, state_map: np.ndarray | None = None) -> Any:
        return _StageSequenceFactory(self, stage, state_map=state_map)

    def _read_features(self, sample_id: str) -> tuple[np.ndarray, tuple[int, ...]]:
        if self.feature_reader is None:
            if self.pca is None or self.frame_reader is None:
                raise HMMStageError("FeatureReader is not ready; load or fit train PCA first")
            self.feature_reader = FeatureReader(self.frame_reader, self.pca)
        values, frame_indices = self.feature_reader.read_features(sample_id)
        features = np.asarray(values, dtype=np.float32)
        indices = tuple(int(value) for value in frame_indices)
        if features.ndim != 2 or len(features) != len(indices) or not len(features):
            raise HMMStageError(f"Invalid feature/frame index rows for {sample_id}")
        return features, indices

    def _graph(self, sample: Sample, *, state_map: np.ndarray | None = None):
        tokens: str | Sequence[str | None]
        if sample.data_level == "character":
            tokens = sample.transcription
        elif sample.data_level == "line":
            tokens = list(sample.transcription)
        else:
            raise GraphError(f"Unsupported HMM data level {sample.data_level!r}")
        return build_transcript_graph(
            tokens,
            self.vocabulary.class_to_id,
            num_lexical_classes=len(self.vocabulary.classes),
            data_level=sample.data_level,
            state_map=state_map,
        )

    def _manifest(self, stage: str, *, expected_role: str) -> StageManifest:
        try:
            manifest = self.stage_manifests[stage]
        except KeyError as exc:
            raise HMMStageError(f"Required stage manifest {stage!r} is missing") from exc
        if manifest.split_role != expected_role:
            raise HMMStageError(f"Manifest {stage!r} must have split_role={expected_role!r}")
        unknown = set(manifest.sample_ids) - set(self.samples)
        if unknown:
            raise HMMStageError(f"Manifest {stage!r} references missing sample IDs: {sorted(unknown)[:8]}")
        if expected_role == "train" and "icdar" in manifest.stage.lower():
            raise HMMStageError("ICDAR samples cannot enter an HMM training manifest")
        return manifest

    def _validate_shared_ocr_training_manifests(self) -> None:
        m0 = self._manifest("m0_train", expected_role="train")
        m1 = self._manifest("m1_train", expected_role="train")
        if set(m0.sample_ids) != set(m1.sample_ids):
            raise HMMStageError("M0 and M1 must use the same OCR training sample IDs")
        if m0.source_manifest_hash != m1.source_manifest_hash:
            raise HMMStageError("M0 and M1 source manifest hashes differ")

    def _m0_hashes(self, pca: StreamingPCA) -> tuple[str, str]:
        manifest = self._manifest("m0_train", expected_role="train")
        selected = self._prepare_stage_ids("m0_train")
        data_hash = stable_fingerprint({
            "manifest_hash": manifest.manifest_hash,
            "selected_sample_ids": selected,
            "pca_fingerprint": pca.fingerprint,
        })
        return data_hash, self._stage_config_hash("m0", data_hash, pca.fingerprint)

    def _stage_config_hash(
        self,
        stage: str,
        data_hash: str,
        pca_fingerprint: str,
        state_map_hash: str | None = None,
    ) -> str:
        immutable_hmm = {
            key: value for key, value in self.hmm_config.items()
            if key not in {"max_em_iterations", "max_session_seconds"}
        }
        immutable_budget = {
            key: self.budget.get(key)
            for key in ("max_samples", "max_lines", "max_frames")
        }
        return stable_fingerprint({
            "stage": stage,
            "mode": self.config.get("mode"),
            "scope": self.config.get("scope"),
            "seed": self.seed,
            "data_hash": data_hash,
            "vocabulary_fingerprint": self.vocabulary.fingerprint,
            "pca_fingerprint": pca_fingerprint,
            "state_map_hash": state_map_hash,
            "hmm": immutable_hmm,
            "sample_budget": immutable_budget,
        })

    def _target_mixtures(self, iteration: int) -> int:
        if iteration <= 4:
            scheduled = 1
        elif iteration <= 8:
            scheduled = 2
        elif iteration <= 12:
            scheduled = 4
        elif iteration <= 16:
            scheduled = 8
        elif iteration <= 20:
            scheduled = 16
        elif iteration <= 24:
            scheduled = 32
        else:
            scheduled = 40
        return min(scheduled, int(self.hmm_config.get("max_mixtures_per_state", 40)))

    def _max_iterations(self) -> int:
        value = int(self.hmm_config.get("max_em_iterations", 40))
        if value <= 0:
            raise HMMStageError("hmm.max_em_iterations must be positive")
        return value

    def _max_session_seconds(self) -> int:
        return int(self.budget.get("max_session_seconds", 86_400))

    def _resume_mode(self) -> str:
        return str(self.config.get("resume", "auto")).strip()

    def _garbage_occupancy(
        self,
        occupancy: np.ndarray,
        *,
        lexical_state_count: int,
    ) -> dict[str, float]:
        values = np.asarray(occupancy, dtype=np.float64)
        output: dict[str, float] = {}
        start = lexical_state_count
        for role_index, role in enumerate(GARBAGE_ROLES):
            first = start + role_index * 5
            output[role] = float(values[first:first + 5].sum()) if first + 5 <= len(values) else 0.0
        return output

    def _normalize_vocabulary(self, value: Vocabulary | Sequence[str]) -> Vocabulary:
        if isinstance(value, Vocabulary):
            return value
        classes = tuple(str(token) for token in value)
        if len(set(classes)) != len(classes) or not classes:
            raise HMMStageError("Vocabulary must contain unique, non-empty lexical classes")
        mapping = {token: index for index, token in enumerate(classes)}
        return Vocabulary(classes, mapping, {token: () for token in classes}, stable_fingerprint(classes))

    def _write_alignment_shard(
        self,
        shard_dir: Path,
        shard_index: int,
        records: Sequence[Mapping[str, Any]],
    ) -> None:
        labels: list[np.ndarray] = []
        offsets = [0]
        for record in records:
            values = np.asarray(record["labels"], dtype=np.int32)
            labels.append(values)
            offsets.append(offsets[-1] + len(values))
        concatenated = np.concatenate(labels) if offsets[-1] else np.empty(0, dtype=np.int32)
        _atomic_npz(
            shard_dir / f"alignment_{shard_index:06d}.npz",
            sample_ids=np.asarray([str(item["sample_id"]) for item in records]),
            offsets=np.asarray(offsets, dtype=np.int64),
            labels=concatenated,
            scores=np.asarray([
                np.nan if item["score"] is None else float(item["score"])
                for item in records
            ], dtype=np.float64),
            statuses=np.asarray([str(item["status"]) for item in records]),
        )


def _atomic_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{path.name}.", suffix=".tmp", dir=path.parent, delete=False
        ) as handle:
            temporary = Path(handle.name)
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _array_hash(values: np.ndarray) -> str:
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _stats_hash(values: tuple[np.ndarray, np.ndarray, np.ndarray]) -> str:
    return stable_fingerprint([_array_hash(np.asarray(item)) for item in values])


def _checkpoint_hash(checkpoint: EMCheckpoint) -> str:
    return stable_fingerprint({
        "iteration": checkpoint.iteration,
        "data_hash": checkpoint.data_hash,
        "config_hash": checkpoint.config_hash,
        "weights": _array_hash(checkpoint.model.weights),
        "means": _array_hash(checkpoint.model.means),
        "variances": _array_hash(checkpoint.model.variances),
        "transition_parameters": None if checkpoint.transition_parameters is None else _array_hash(checkpoint.transition_parameters),
    })


def _pca_fingerprint(
    mean: np.ndarray,
    components: np.ndarray,
    eigenvalues: np.ndarray,
    n_samples: int,
    manifest_hash: str,
) -> str:
    return stable_fingerprint({
        "mean": np.asarray(mean, dtype=np.float32).tolist(),
        "components": np.asarray(components, dtype=np.float32).tolist(),
        "eigenvalues": np.asarray(eigenvalues, dtype=np.float32).tolist(),
        "n_samples": int(n_samples),
        "fit_manifest_hash": manifest_hash,
    })


def _occupancy_summary(values: np.ndarray) -> dict[str, Any]:
    array = np.asarray(values, dtype=np.float64).ravel()
    finite = array[np.isfinite(array)]
    if not len(finite):
        return {"count": 0, "zero_count": 0, "min": None, "median": None, "p95": None, "max": None, "sum": 0.0}
    return {
        "count": int(len(array)),
        "zero_count": int(np.count_nonzero(array == 0)),
        "min": float(np.min(finite)),
        "median": float(np.median(finite)),
        "p95": float(np.percentile(finite, 95)),
        "max": float(np.max(finite)),
        "sum": float(np.sum(finite)),
    }


def _resource_snapshot(root: Path) -> dict[str, Any]:
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    peak_bytes = peak if os.uname().sysname == "Darwin" else peak * 1024
    usage = os.statvfs(root if root.exists() else root.parent)
    free_bytes = usage.f_bavail * usage.f_frsize
    return {"peak_rss_bytes": peak_bytes, "free_disk_bytes": int(free_bytes)}


def _target_lexical_leaves(
    num_lexical_classes: int,
    *,
    garbage_class_count: int = len(GARBAGE_ROLES),
) -> int:
    """Compute the spec's subset PHMM budget using garbage classes, not states."""
    if num_lexical_classes <= 0 or garbage_class_count < 0:
        raise HMMStageError("Lexical and garbage class counts are invalid")
    return min(
        num_lexical_classes,
        max(1, math.floor(0.60 * (num_lexical_classes + garbage_class_count)) - garbage_class_count),
    )
