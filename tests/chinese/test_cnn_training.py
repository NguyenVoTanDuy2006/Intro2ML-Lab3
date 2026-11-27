"""Logical-batch scheduling and resumability contracts for M2."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

try:
    import torch
    from lab3.chinese.training.cnn_runner import (
        LogicalBatchScheduler,
        FrameBatchTrainer,
        masked_frame_cross_entropy,
    )
except ImportError:
    torch = None
    LogicalBatchScheduler = FrameBatchTrainer = masked_frame_cross_entropy = None


class CNNTrainingTests(unittest.TestCase):
    def test_scheduler_counts_optimizer_batches_and_decays_each_crossed_threshold(self) -> None:
        self.assertIsNotNone(torch, "PyTorch is required for M2 training")
        self.assertIsNotNone(LogicalBatchScheduler)
        parameter = torch.nn.Parameter(torch.ones(()))
        optimizer = torch.optim.SGD([parameter], lr=0.01)
        scheduler = LogicalBatchScheduler(
            optimizer, decay_factor=0.92, interval_steps=4_000
        )
        for _ in range(4_001):
            scheduler.step()
        self.assertEqual(scheduler.optimizer_steps, 4_001)
        self.assertEqual(scheduler.decay_count, 1)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 0.01 * 0.92)

    def test_trainer_uses_one_optimizer_step_for_one_logical_frame_batch(self) -> None:
        self.assertIsNotNone(FrameBatchTrainer)
        model = torch.nn.Linear(4, 3)
        trainer = FrameBatchTrainer(
            model,
            device="cpu",
            learning_rate=0.01,
            momentum=0.9,
            weight_decay=0.0001,
            logical_batch_frames=5,
            physical_batch_frames=2,
        )
        frames = torch.randn(5, 4)
        targets = torch.tensor([0, 1, 2, 0, 1])
        report = trainer.train_logical_batch(frames, targets)
        self.assertEqual(report["valid_frames"], 5)
        self.assertEqual(report["physical_microbatches"], 3)
        self.assertEqual(report["optimizer_steps"], 1)
        self.assertEqual(trainer.scheduler.optimizer_steps, 1)
        self.assertTrue(torch.isfinite(torch.tensor(report["loss"])))

    def test_singleton_tail_uses_frozen_batch_norm_statistics(self) -> None:
        self.assertIsNotNone(FrameBatchTrainer)
        model = torch.nn.Sequential(
            torch.nn.BatchNorm2d(1),
            torch.nn.Flatten(),
            torch.nn.Linear(1, 2),
        )
        trainer = FrameBatchTrainer(
            model,
            device="cpu",
            logical_batch_frames=1,
            physical_batch_frames=1,
        )
        report = trainer.train_logical_batch(torch.randn(1, 1, 1, 1), torch.tensor([0]))
        self.assertTrue(torch.isfinite(torch.tensor(report["loss"])))
        self.assertEqual(trainer.singleton_bn_fallbacks, 1)

    def test_checkpoint_resume_restores_model_optimizer_scheduler_and_counters(self) -> None:
        self.assertIsNotNone(FrameBatchTrainer)
        model = torch.nn.Linear(4, 3)
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "cnn_checkpoint.pt"
            trainer = FrameBatchTrainer(
                model,
                device="cpu",
                learning_rate=0.01,
                momentum=0.9,
                weight_decay=0.0001,
                logical_batch_frames=2,
                physical_batch_frames=2,
                data_hash="train-manifest-hash",
                config_hash="m2-config-hash",
            )
            trainer.train_logical_batch(torch.randn(2, 4), torch.tensor([0, 1]))
            trainer.epoch = 1
            trainer.save_checkpoint(checkpoint)
            expected = {key: value.detach().clone() for key, value in model.state_dict().items()}

            resumed_model = torch.nn.Linear(4, 3)
            resumed = FrameBatchTrainer(
                resumed_model,
                device="cpu",
                learning_rate=0.01,
                momentum=0.9,
                weight_decay=0.0001,
                logical_batch_frames=2,
                physical_batch_frames=2,
                data_hash="train-manifest-hash",
                config_hash="m2-config-hash",
            )
            resumed.load_checkpoint(checkpoint)
            self.assertEqual(resumed.epoch, 1)
            self.assertEqual(resumed.scheduler.optimizer_steps, 1)
            for key, value in resumed_model.state_dict().items():
                self.assertTrue(torch.equal(value, expected[key]))

            incompatible = FrameBatchTrainer(
                torch.nn.Linear(4, 3),
                device="cpu",
                learning_rate=0.01,
                momentum=0.9,
                weight_decay=0.0001,
                logical_batch_frames=2,
                physical_batch_frames=2,
                data_hash="different-train-manifest",
                config_hash="m2-config-hash",
            )
            with self.assertRaisesRegex(ValueError, "data_hash"):
                incompatible.load_checkpoint(checkpoint)


if __name__ == "__main__":
    unittest.main()
