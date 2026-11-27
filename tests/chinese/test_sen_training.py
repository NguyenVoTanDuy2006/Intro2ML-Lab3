"""Variable-length SEN data, writer split, IDL, and scheduler contracts."""

from __future__ import annotations

import unittest
import tempfile
from pathlib import Path

try:
    import numpy as np
    import torch
    from lab3.chinese.data.manifest import Sample
    from lab3.chinese.training.sen_data import (
        LengthBucketBatchSampler,
        SenDataError,
        collate_sequences,
        masked_idl_loss,
        validate_sen_writer_split,
    )
    from lab3.chinese.training.sen_runner import SENBatchTrainer, SENLearningRateScheduler
    from lab3.chinese.evaluation.writer_metrics import writer_metrics
except ImportError:
    np = torch = None
    Sample = LengthBucketBatchSampler = SenDataError = collate_sequences = None
    masked_idl_loss = validate_sen_writer_split = SENLearningRateScheduler = None
    writer_metrics = SENBatchTrainer = None


def _sample(sample_id: str, writer: int) -> Sample:
    return Sample(
        sample_id=sample_id, source_dataset="HWDB2.0", source_partition="train",
        member_path="001-P16.dgrl", record_offset=None, line_index=0,
        data_level="line", transcription="你好", raw_tags=("c4e3", "bac3"),
        canonical_writer_id=f"HWDB2.0:{writer:03d}", writer_id=f"{writer:03d}",
        sen_writer_id=writer, width=50, height=24,
    )


class SENTrainingDataTests(unittest.TestCase):
    def test_length_buckets_are_deterministic_and_cover_every_index_once(self) -> None:
        self.assertIsNotNone(LengthBucketBatchSampler)
        lengths = [17, 2, 10, 4, 16, 3, 9, 5, 12]
        first = list(LengthBucketBatchSampler(lengths, batch_size=3, seed=42).batches(epoch=2))
        second = list(LengthBucketBatchSampler(lengths, batch_size=3, seed=42).batches(epoch=2))
        self.assertEqual(first, second)
        flattened = [index for batch in first for index in batch]
        self.assertEqual(sorted(flattened), list(range(len(lengths))))
        self.assertTrue(all(0 < len(batch) <= 3 for batch in first))

    def test_collate_pads_sequences_and_preserves_valid_lengths_and_writer_ids(self) -> None:
        self.assertTrue(callable(collate_sequences))
        batch, lengths, writer_ids = collate_sequences([
            (np.ones((2, 1, 48, 48), dtype=np.float32), 1),
            (np.full((3, 1, 48, 48), 2, dtype=np.float32), 4),
        ])
        self.assertEqual(tuple(batch.shape), (2, 3, 1, 48, 48))
        self.assertEqual(lengths.tolist(), [2, 3])
        self.assertEqual(writer_ids.tolist(), [1, 4])
        self.assertTrue(torch.equal(batch[0, 2], torch.zeros_like(batch[0, 2])))

    def test_idl_loss_masks_invalid_images_and_backpropagates(self) -> None:
        self.assertTrue(callable(masked_idl_loss))
        logits = torch.tensor([[4.0, 0.0], [0.0, 4.0], [100.0, -100.0]], requires_grad=True)
        labels = torch.tensor([0, 1, 1])
        valid = torch.tensor([True, True, False])
        loss = masked_idl_loss(logits, labels, valid_mask=valid)
        expected = torch.nn.functional.cross_entropy(logits[:2], labels[:2])
        torch.testing.assert_close(loss, expected)
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(float(logits.grad[2].abs().sum()), 0.0)

    def test_writer_metrics_reports_top_one_accuracy(self) -> None:
        self.assertTrue(callable(writer_metrics))
        result = writer_metrics(torch.tensor([[3.0, 0.0], [0.0, 3.0], [2.0, 1.0]]),
                                torch.tensor([0, 1, 1]))
        self.assertEqual((result.correct, result.total), (2, 3))
        self.assertAlmostEqual(result.top1_accuracy, 2 / 3)

    def test_sen_writer_split_has_disjoint_samples_and_dev_class_coverage(self) -> None:
        self.assertTrue(callable(validate_sen_writer_split))
        report = validate_sen_writer_split(
            [_sample("train-a", 1), _sample("train-b", 2)],
            [_sample("dev-a", 1), _sample("dev-b", 2)],
        )
        self.assertEqual(report["shared_writer_classes"], 2)
        with self.assertRaisesRegex(SenDataError, "writer classes"):
            validate_sen_writer_split([_sample("train-a", 1)], [_sample("dev-b", 2)])
        with self.assertRaisesRegex(SenDataError, "overlap"):
            validate_sen_writer_split([_sample("same", 1)], [_sample("same", 1)])


class SENSchedulerTests(unittest.TestCase):
    def test_valid_frame_scheduler_tracks_both_units_and_resumes_across_thresholds(self) -> None:
        self.assertIsNotNone(SENLearningRateScheduler)
        parameter = torch.nn.Parameter(torch.ones(()))
        optimizer = torch.optim.SGD([parameter], lr=0.1)
        scheduler = SENLearningRateScheduler(
            optimizer, decay_unit="valid_frames_seen", interval=10, decay_factor=0.92
        )
        scheduler.step(valid_frames=7, images=1)
        scheduler.step(valid_frames=8, images=2)
        self.assertEqual(scheduler.valid_frames_seen, 15)
        self.assertEqual(scheduler.images_seen, 3)
        self.assertEqual(scheduler.decay_count, 1)
        self.assertAlmostEqual(optimizer.param_groups[0]["lr"], 0.092)

        resumed_optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(()))], lr=0.1)
        resumed = SENLearningRateScheduler(
            resumed_optimizer, decay_unit="valid_frames_seen", interval=10, decay_factor=0.92
        )
        resumed.load_state_dict(scheduler.state_dict())
        resumed.step(valid_frames=5, images=1)
        self.assertEqual(resumed.valid_frames_seen, 20)
        self.assertEqual(resumed.images_seen, 4)
        self.assertEqual(resumed.decay_count, 2)
        self.assertAlmostEqual(resumed_optimizer.param_groups[0]["lr"], 0.1 * 0.92**2)

    def test_image_scheduler_uses_image_count_not_frame_count(self) -> None:
        self.assertIsNotNone(SENLearningRateScheduler)
        optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(()))], lr=0.1)
        scheduler = SENLearningRateScheduler(
            optimizer, decay_unit="images_seen", interval=3, decay_factor=0.92
        )
        scheduler.step(valid_frames=100, images=2)
        self.assertEqual(scheduler.decay_count, 0)
        scheduler.step(valid_frames=1, images=2)
        self.assertEqual(scheduler.valid_frames_seen, 101)
        self.assertEqual(scheduler.images_seen, 4)
        self.assertEqual(scheduler.decay_count, 1)


class SENTrainerTests(unittest.TestCase):
    def test_trainer_accumulates_images_and_checkpoint_resume_restores_counters(self) -> None:
        self.assertIsNotNone(SENBatchTrainer)

        class TinyEncoder(torch.nn.Module):
            def forward(self, frames):
                scalar = frames.mean(dim=(1, 2, 3))
                return scalar[:, None].expand(-1, 250)

        from lab3.chinese.models.sen import SEN
        torch.manual_seed(42)
        model = SEN(num_writers=3, hidden_size=4, image_encoder=TinyEncoder())
        trainer = SENBatchTrainer(
            model,
            device="cpu",
            learning_rate=0.1,
            logical_batch_images=2,
            physical_batch_images=1,
            decay_unit="images_seen",
            decay_interval=2,
            data_hash="sen-train-hash",
            config_hash="sen-config-hash",
        )
        sequences = [
            (np.ones((2, 1, 48, 48), dtype=np.float32), 0),
            (np.full((1, 1, 48, 48), 2, dtype=np.float32), 1),
        ]
        report = trainer.train_logical_batch(sequences)
        self.assertEqual(report["valid_images"], 2)
        self.assertEqual(report["valid_frames"], 3)
        self.assertEqual(report["optimizer_steps"], 1)
        self.assertTrue(torch.isfinite(torch.tensor(report["idl_loss"])))

        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "sen.pt"
            trainer.epoch = 1
            trainer.save_checkpoint(path)
            expected = {key: value.detach().clone() for key, value in model.state_dict().items()}
            resumed_model = SEN(num_writers=3, hidden_size=4, image_encoder=TinyEncoder())
            resumed = SENBatchTrainer(
                resumed_model,
                device="cpu",
                learning_rate=0.1,
                logical_batch_images=2,
                physical_batch_images=1,
                decay_unit="images_seen",
                decay_interval=2,
                data_hash="sen-train-hash",
                config_hash="sen-config-hash",
            )
            resumed.load_checkpoint(path)
            self.assertEqual(resumed.epoch, 1)
            self.assertEqual(resumed.scheduler.images_seen, 2)
            for name, value in resumed_model.state_dict().items():
                self.assertTrue(torch.equal(value, expected[name]))
if __name__ == "__main__":
    unittest.main()
