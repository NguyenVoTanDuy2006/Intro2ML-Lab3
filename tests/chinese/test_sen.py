"""Architecture and published custom-GRU equation contracts for SEN."""

from __future__ import annotations

import unittest

try:
    import torch
    from lab3.chinese.models.sen import CustomGRUCell, SEN, SENImageEncoder, masked_mean_pool
except ImportError:
    torch = None
    CustomGRUCell = SEN = SENImageEncoder = masked_mean_pool = None


class SENModelTests(unittest.TestCase):
    def test_encoder_has_five_convolutions_and_four_pools_with_250d_output(self) -> None:
        self.assertIsNotNone(torch, "PyTorch is required for SEN")
        self.assertIsNotNone(SENImageEncoder)
        encoder = SENImageEncoder()
        convs = [layer for layer in encoder.modules() if isinstance(layer, torch.nn.Conv2d)]
        pools = [layer for layer in encoder.modules() if isinstance(layer, torch.nn.MaxPool2d)]
        self.assertEqual(len(convs), 5)
        self.assertEqual(len(pools), 4)
        self.assertEqual([layer.out_channels for layer in convs], [50, 100, 150, 200, 250])
        features = encoder.to("meta")(torch.empty((2, 1, 48, 48), device="meta"))
        self.assertEqual(tuple(features.shape), (2, 250))

    def test_custom_gru_cell_matches_equations_10_through_13(self) -> None:
        self.assertIsNotNone(torch, "PyTorch is required for the custom GRU")
        self.assertIsNotNone(CustomGRUCell)
        cell = CustomGRUCell(input_size=2, hidden_size=2)
        values = {
            "W_r": [[0.10, -0.20], [0.30, 0.40]],
            "U_r": [[-0.30, 0.20], [0.10, 0.25]],
            "b_r": [0.05, -0.04],
            "W_z": [[0.20, 0.10], [-0.10, 0.30]],
            "U_z": [[0.15, -0.05], [0.20, 0.10]],
            "b_z": [-0.02, 0.07],
            "W_n": [[-0.10, 0.25], [0.35, -0.15]],
            "U_n": [[0.30, 0.05], [-0.20, 0.40]],
            "b_n": [0.01, -0.03],
        }
        with torch.no_grad():
            for name, value in values.items():
                getattr(cell, name).copy_(torch.tensor(value, dtype=torch.float32))
        x = torch.tensor([[0.2, -0.4]])
        h = torch.tensor([[0.1, 0.3]])

        r = torch.sigmoid(torch.nn.functional.linear(x, cell.W_r) +
                           torch.nn.functional.linear(h, cell.U_r) + cell.b_r)
        z = torch.sigmoid(torch.nn.functional.linear(x, cell.W_z) +
                           torch.nn.functional.linear(h, cell.U_z) + cell.b_z)
        candidate = torch.tanh(torch.nn.functional.linear(x, cell.W_n) +
                               torch.nn.functional.linear(r * h, cell.U_n) + cell.b_n)
        expected = z * h + (1.0 - z) * candidate

        actual = cell(x, h)
        self.assertTrue(torch.allclose(actual, expected, atol=1e-7, rtol=1e-6))

    def test_sen_returns_200d_local_and_global_embeddings_and_writer_logits(self) -> None:
        self.assertIsNotNone(SEN)
        model = SEN(num_writers=7, hidden_size=200)
        class TinyEncoder(torch.nn.Module):
            def forward(self, frames):
                scalar = frames.mean(dim=(1, 2, 3), keepdim=False)
                return scalar[:, None].expand(-1, 250)

        model.image_encoder = TinyEncoder()
        frames = torch.zeros((2, 3, 1, 48, 48))
        lengths = torch.tensor([2, 3])
        local, global_style = model.encode_embeddings(frames, lengths)
        logits = model(frames, lengths)
        self.assertEqual(tuple(local.shape), (2, 3, 200))
        self.assertEqual(tuple(global_style.shape), (2, 200))
        self.assertEqual(tuple(logits.shape), (2, 7))

    def test_padding_does_not_enter_the_cnn_or_change_valid_sen_embeddings(self) -> None:
        self.assertIsNotNone(SEN)
        class CountingEncoder(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.frame_count = 0

            def forward(self, frames):
                self.frame_count = len(frames)
                scalar = frames.mean(dim=(1, 2, 3))
                return scalar[:, None].expand(-1, 250)

        model = SEN(num_writers=3, hidden_size=4)
        encoder = CountingEncoder()
        model.image_encoder = encoder
        lengths = torch.tensor([2, 3])
        frames = torch.randn((2, 3, 1, 48, 48))
        local_before, global_before = model.encode_embeddings(frames, lengths)
        self.assertEqual(encoder.frame_count, 5)
        changed_padding = frames.clone()
        changed_padding[0, 2] = 10_000.0
        local_after, global_after = model.encode_embeddings(changed_padding, lengths)
        self.assertEqual(encoder.frame_count, 5)
        torch.testing.assert_close(local_before[0, :2], local_after[0, :2])
        torch.testing.assert_close(global_before, global_after)
        self.assertEqual(float(local_after[0, 2].detach().abs().sum()), 0.0)

    def test_masked_mean_pool_uses_only_valid_timesteps(self) -> None:
        self.assertTrue(callable(masked_mean_pool))
        local = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [100.0, 200.0]]])
        pooled = masked_mean_pool(local, torch.tensor([2]))
        torch.testing.assert_close(pooled, torch.tensor([[2.0, 3.0]]))


if __name__ == "__main__":
    unittest.main()
