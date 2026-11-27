"""Local style, fusion, and adaptation-layer contracts for FAST."""

from __future__ import annotations

import unittest

import torch

from lab3.chinese.models.fast import (
    ChannelAdapter,
    StyleFusion,
    build_local_context,
)


class FASTModelTests(unittest.TestCase):
    def test_full_window_replicates_valid_boundaries_and_ignores_padding(self) -> None:
        local = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [99.0, 100.0]]])

        actual = build_local_context(
            local, torch.tensor([3]), tau=1, strategy="full_window"
        )

        self.assertEqual(tuple(actual.shape), (1, 4, 6))
        torch.testing.assert_close(
            actual[0, :3],
            torch.tensor([
                [1.0, 2.0, 1.0, 2.0, 3.0, 4.0],
                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                [3.0, 4.0, 5.0, 6.0, 5.0, 6.0],
            ]),
        )
        self.assertEqual(float(actual[0, 3].abs().sum()), 0.0)

    def test_three_point_context_uses_tau_endpoints_and_replicates_short_lines(self) -> None:
        local = torch.tensor([[[1.0], [2.0], [3.0], [77.0]]])

        actual = build_local_context(
            local, torch.tensor([3]), tau=2, strategy="three_point"
        )

        self.assertEqual(tuple(actual.shape), (1, 4, 3))
        torch.testing.assert_close(
            actual[0, :3], torch.tensor([[1.0, 1.0, 3.0], [1.0, 2.0, 3.0], [1.0, 3.0, 3.0]])
        )
        self.assertEqual(float(actual[0, 3].abs().sum()), 0.0)

    def test_zero_tau_has_one_current_state_for_both_context_conventions(self) -> None:
        local = torch.randn(2, 3, 5)
        lengths = torch.tensor([3, 2])
        for strategy in ("full_window", "three_point"):
            with self.subTest(strategy=strategy):
                actual = build_local_context(local, lengths, tau=0, strategy=strategy)
                self.assertEqual(tuple(actual.shape), (2, 3, 5))
                torch.testing.assert_close(actual[0], local[0])
                torch.testing.assert_close(actual[1, :2], local[1, :2])
                self.assertEqual(float(actual[1, 2].abs().sum()), 0.0)

    def test_each_fusion_strategy_returns_hidden_width_and_checks_runtime_dimension(self) -> None:
        local = torch.randn(2, 4, 200)
        global_style = torch.randn(2, 200)
        lengths = torch.tensor([4, 2])
        cases = (
            ("without_global", 1, "full_window", 600),
            ("connection_1", 2, "three_point", 600),
            ("connection_2", 3, "full_window", 1400),
        )
        for strategy, tau, context, expected_dim in cases:
            with self.subTest(strategy=strategy):
                fusion = StyleFusion(
                    hidden_size=200, tau=tau,
                    strategy=strategy, local_context=context,
                )
                self.assertEqual(fusion.local_dim, expected_dim)
                result = fusion(
                    local,
                    None if strategy == "without_global" else global_style,
                    lengths,
                )
                self.assertEqual(tuple(result.shape), (2, 4, 200))
                self.assertEqual(float(result[1, 2:].detach().abs().sum()), 0.0)

    def test_channel_adapters_have_paper_channel_widths_and_small_identity_outputs(self) -> None:
        widths = (100, 100, 200, 300, 300)
        adapters = [ChannelAdapter(200, width) for width in widths]

        self.assertEqual([adapter.out_features for adapter in adapters], list(widths))
        self.assertEqual(sum(sum(p.numel() for p in adapter.parameters()) for adapter in adapters), 201_000)
        for adapter in adapters:
            self.assertLess(float(adapter.projection.weight.detach().std()), 0.002)
            self.assertEqual(float(adapter.projection.bias.detach().abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
