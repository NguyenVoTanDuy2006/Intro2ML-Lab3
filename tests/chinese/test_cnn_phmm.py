"""Architecture and frame-loss contracts for the M2 CNN–PHMM model."""

from __future__ import annotations

import unittest

try:
    import torch
    from lab3.chinese.models.cnn_phmm import CNNPHMM
    from lab3.chinese.training.cnn_runner import masked_frame_cross_entropy
except ImportError:
    torch = None
    CNNPHMM = masked_frame_cross_entropy = None


class CNNPHMMArchitectureTests(unittest.TestCase):
    def test_architecture_has_published_convolution_and_pooling_layers(self) -> None:
        self.assertIsNotNone(torch, "PyTorch is required for the M2 model")
        self.assertIsNotNone(CNNPHMM)
        model = CNNPHMM(num_states=22_080)
        convs = [layer for layer in model.modules() if isinstance(layer, torch.nn.Conv2d)]
        pools = [layer for layer in model.modules() if isinstance(layer, torch.nn.MaxPool2d)]
        self.assertEqual(len(convs), 14)
        self.assertEqual(len(pools), 4)
        self.assertEqual(convs[0].in_channels, 1)
        self.assertEqual(convs[0].out_channels, 100)
        self.assertEqual(convs[-1].out_channels, 700)
        self.assertEqual(model.fc1.in_features, 700)
        self.assertEqual(model.fc1.out_features, 500)
        self.assertEqual(model.fc2.out_features, 22_080)

    def test_meta_forward_preserves_exact_spatial_schedule_and_dynamic_state_head(self) -> None:
        self.assertIsNotNone(CNNPHMM)
        model = CNNPHMM(num_states=37).to("meta")
        frames = torch.empty((2, 1, 48, 48), device="meta")
        features = model.forward_features(frames)
        logits = model(frames)
        self.assertEqual(tuple(features.shape), (2, 700, 1, 1))
        self.assertEqual(tuple(logits.shape), (2, 37))

    def test_valid_frame_cross_entropy_ignores_masked_padding_and_backpropagates(self) -> None:
        self.assertIsNotNone(torch, "PyTorch is required for the M2 loss")
        self.assertTrue(callable(masked_frame_cross_entropy))
        logits = torch.tensor(
            [[3.0, 0.0], [0.0, 3.0], [100.0, -100.0]],
            requires_grad=True,
        )
        targets = torch.tensor([0, 1, 1])
        mask = torch.tensor([True, True, False])

        loss = masked_frame_cross_entropy(logits, targets, valid_mask=mask)
        expected = torch.nn.functional.cross_entropy(logits[:2], targets[:2])
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.allclose(loss, expected))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(float(logits.grad[2].abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
