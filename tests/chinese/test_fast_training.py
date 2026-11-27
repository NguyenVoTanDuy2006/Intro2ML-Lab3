"""FAST freezing, gradient routing, and extended-checkpoint contracts."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from lab3.chinese.models.cnn_phmm import CNNPHMM
from lab3.chinese.models.fast import FAST
from lab3.chinese.models.sen import SEN
from lab3.chinese.training.fast_runner import FASTBatchTrainer, load_fast_initialization


class TinyImageEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.projection = nn.Linear(1, 250)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.projection(frames.mean(dim=(1, 2, 3), keepdim=False)[:, None])


def _model() -> FAST:
    sen = SEN(num_writers=3, hidden_size=200, image_encoder=TinyImageEncoder())
    return FAST(
        CNNPHMM(num_states=7), sen,
        fusion_strategy="connection_2", tau=1, local_context="full_window",
    )


class FASTTrainingTests(unittest.TestCase):
    def test_source_checkpoints_load_strictly_and_return_locked_hashes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            m2_path = Path(temporary) / "m2.pt"
            m3_path = Path(temporary) / "m3.pt"
            backbone = CNNPHMM(num_states=7)
            sen = SEN(num_writers=3, hidden_size=200)
            torch.save({
                "schema_version": 1, "num_states": 7,
                "model_state_dict": backbone.state_dict(),
            }, m2_path)
            torch.save({
                "schema_version": 1, "num_writers": 3,
                "model_state_dict": sen.state_dict(),
            }, m3_path)

            model, hashes = load_fast_initialization(
                m2_path, m3_path,
                fusion_strategy="connection_2", tau=1,
                local_context="full_window", expected_num_writers=3,
            )

            self.assertEqual(model.backbone.num_states, 7)
            self.assertEqual(model.sen.num_writers, 3)
            self.assertEqual(hashes["m2_hash"], __import__("hashlib").sha256(m2_path.read_bytes()).hexdigest())
            self.assertEqual(hashes["m3_hash"], __import__("hashlib").sha256(m3_path.read_bytes()).hexdigest())

    def test_source_checkpoint_rejects_mismatched_writer_head(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            m2_path = Path(temporary) / "m2.pt"
            m3_path = Path(temporary) / "m3.pt"
            torch.save({
                "schema_version": 1, "num_states": 7,
                "model_state_dict": CNNPHMM(num_states=7).state_dict(),
            }, m2_path)
            torch.save({
                "schema_version": 1, "num_writers": 3,
                "model_state_dict": SEN(num_writers=3).state_dict(),
            }, m3_path)
            with self.assertRaisesRegex(ValueError, "writer count"):
                load_fast_initialization(
                    m2_path, m3_path,
                    fusion_strategy="connection_2", tau=1,
                    local_context="full_window", expected_num_writers=4,
                )

    def test_backbone_and_writer_classifier_are_frozen_and_bn_stays_in_eval(self) -> None:
        model = _model()

        model.train()

        self.assertTrue(all(not parameter.requires_grad for parameter in model.backbone.parameters()))
        self.assertTrue(all(not parameter.requires_grad for parameter in model.sen.classifier.parameters()))
        self.assertTrue(all(not module.training for module in model.backbone.modules()
                            if isinstance(module, nn.BatchNorm2d)))
        self.assertTrue(all(parameter.requires_grad for parameter in model.sen.gru.parameters()))
        self.assertTrue(all(parameter.requires_grad for parameter in model.fusion.parameters()))
        self.assertTrue(all(parameter.requires_grad for parameter in model.adapters.parameters()))
        parameter_counts = model.parameter_counts()
        self.assertEqual(parameter_counts["trainable_adapters"], 201_000)
        self.assertEqual(
            parameter_counts["trainable_total"],
            parameter_counts["trainable_sen_encoder_and_gru"]
            + parameter_counts["trainable_fusion"]
            + parameter_counts["trainable_adapters"],
        )

    def test_zero_adapters_reproduce_baseline_logits_exactly(self) -> None:
        model = _model().eval()
        with torch.no_grad():
            for adapter in model.adapters:
                adapter.projection.weight.zero_()
                adapter.projection.bias.zero_()
            frames = torch.randn(1, 2, 1, 48, 48)
            lengths = torch.tensor([2])
            expected = model.backbone(frames.reshape(2, 1, 48, 48)).reshape(1, 2, -1)
            actual = model(frames, lengths)

        torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)

    def test_optimizer_updates_style_path_but_not_frozen_backbone_or_classifier(self) -> None:
        model = _model()
        backbone_before = {key: value.clone() for key, value in model.backbone.state_dict().items()}
        classifier_before = {key: value.clone() for key, value in model.sen.classifier.state_dict().items()}
        trainer = FASTBatchTrainer(
            model, device="cpu", learning_rate=0.001, momentum=0.9,
            weight_decay=0.5, m2_hash="m2-input", m3_hash="m3-input",
            data_hash="line-manifest", config_hash="fast-config",
            physical_batch_frames=1,
        )
        frames = torch.randn(1, 3, 1, 48, 48)
        report = trainer.train_batch(frames, torch.tensor([2]), torch.tensor([[1, 3, -1]]))

        self.assertTrue(torch.isfinite(torch.tensor(report["loss"])))
        self.assertEqual(report["valid_frames"], 2)
        self.assertTrue(any(parameter.grad is not None and bool(parameter.grad.abs().sum())
                            for parameter in model.sen.gru.parameters()))
        self.assertTrue(any(parameter.grad is not None and bool(parameter.grad.abs().sum())
                            for parameter in model.fusion.parameters()))
        self.assertTrue(any(parameter.grad is not None and bool(parameter.grad.abs().sum())
                            for parameter in model.adapters.parameters()))
        self.assertTrue(all(parameter.grad is None for parameter in model.backbone.parameters()))
        self.assertTrue(all(parameter.grad is None for parameter in model.sen.classifier.parameters()))
        for key, value in model.backbone.state_dict().items():
            self.assertTrue(torch.equal(value, backbone_before[key]), key)
        for key, value in model.sen.classifier.state_dict().items():
            self.assertTrue(torch.equal(value, classifier_before[key]), key)
        optimized = {id(parameter) for group in trainer.optimizer.param_groups for parameter in group["params"]}
        self.assertFalse(any(id(parameter) in optimized for parameter in model.backbone.parameters()))
        self.assertFalse(any(id(parameter) in optimized for parameter in model.sen.classifier.parameters()))

    def test_e13_resume_preserves_optimizer_and_locked_source_hashes_for_e14(self) -> None:
        initial = _model()
        initial_state = {key: value.detach().clone() for key, value in initial.state_dict().items()}
        with tempfile.TemporaryDirectory() as temporary:
            e13 = Path(temporary) / "E13_epoch1.pt"
            e14 = Path(temporary) / "E14_epoch2.pt"
            first = FASTBatchTrainer(
                initial, device="cpu", m2_hash="locked-m2", m3_hash="locked-m3",
                data_hash="same-lines", config_hash="same-run-config",
            )
            first.train_batch(torch.randn(1, 1, 1, 48, 48), torch.tensor([1]), torch.tensor([[2]]))
            first.epoch = 1
            first.save_checkpoint(e13)
            with self.assertRaisesRegex(ValueError, "immutable FAST checkpoint"):
                first.save_checkpoint(e13)
            optimizer_state = first.optimizer.state_dict()

            resumed_model = _model()
            resumed_model.load_state_dict(initial_state, strict=True)
            resumed = FASTBatchTrainer(
                resumed_model, device="cpu", m2_hash="locked-m2", m3_hash="locked-m3",
                data_hash="same-lines", config_hash="same-run-config",
            )
            resumed.load_checkpoint(e13)
            self.assertEqual(resumed.epoch, 1)
            self.assertEqual(resumed.optimizer.state_dict()["state"].keys(), optimizer_state["state"].keys())
            resumed.train_batch(torch.randn(1, 1, 1, 48, 48), torch.tensor([1]), torch.tensor([[2]]))
            resumed.epoch = 2
            resumed.save_checkpoint(e14)
            payload = torch.load(e14, map_location="cpu", weights_only=False)
            self.assertEqual(payload["epoch"], 2)
            self.assertEqual(payload["m2_hash"], "locked-m2")
            self.assertEqual(payload["m3_hash"], "locked-m3")

            incompatible = FASTBatchTrainer(
                _model(), device="cpu", m2_hash="changed-m2", m3_hash="locked-m3",
                data_hash="same-lines", config_hash="same-run-config",
            )
            with self.assertRaisesRegex(ValueError, "m2_hash"):
                incompatible.load_checkpoint(e13)

            code_changed = FASTBatchTrainer(
                _model(), device="cpu", m2_hash="locked-m2", m3_hash="locked-m3",
                data_hash="same-lines", config_hash="same-run-config",
                source_code_hash="different-source-code",
            )
            with self.assertRaisesRegex(ValueError, "source_code_hash"):
                code_changed.load_checkpoint(e13)


if __name__ == "__main__":
    unittest.main()
