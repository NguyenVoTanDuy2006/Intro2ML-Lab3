"""Tests for transcript graph topology and log-space HMM scoring."""

from __future__ import annotations

import math
import unittest

import numpy as np

try:
    from lab3.chinese.hmm import graph as graph_module
except ImportError:
    graph_module = None

try:
    from lab3.chinese.hmm.gmm import DiagonalGMM, forward_backward
except ImportError:
    DiagonalGMM = forward_backward = None


class TranscriptGraphTests(unittest.TestCase):
    def test_graph_builder_is_available(self) -> None:
        self.assertIsNotNone(graph_module)
        self.assertTrue(callable(getattr(graph_module, "build_transcript_graph", None)))

    @unittest.skipIf(graph_module is None, "HMM graph has not been implemented")
    def test_line_graph_has_boundaries_optional_gap_and_normalized_arcs(self) -> None:
        graph = graph_module.build_transcript_graph(
            ["啊", "你"], {"啊": 0, "你": 1}, num_lexical_classes=2, data_level="line"
        )
        graph.validate()
        roles = [state.role for state in graph.states]
        self.assertEqual(roles.count("line_start"), 5)
        self.assertEqual(roles.count("line_end"), 5)
        self.assertEqual(roles.count("short_gap"), 5)
        self.assertEqual(roles.count("lexical"), 10)
        self.assertAlmostEqual(float(np.exp(graph.final_log_probs).sum()), 0.5)
        first_char_last = next(i for i, state in enumerate(graph.states)
                               if state.role == "lexical" and state.token_index == 0 and state.position == 4)
        direct_next = next(i for i, state in enumerate(graph.states)
                           if state.role == "lexical" and state.token_index == 1 and state.position == 0)
        gap_first = next(i for i, state in enumerate(graph.states)
                         if state.role == "short_gap" and state.position == 0)
        self.assertAlmostEqual(float(np.exp(graph.transition_log_probs[first_char_last, direct_next])), 0.25)
        self.assertAlmostEqual(float(np.exp(graph.transition_log_probs[first_char_last, gap_first])), 0.25)

    @unittest.skipIf(graph_module is None, "HMM graph has not been implemented")
    def test_character_graph_has_five_left_to_right_states_without_line_blanks(self) -> None:
        graph = graph_module.build_transcript_graph(
            ["啊"], {"啊": 3}, num_lexical_classes=4, data_level="character"
        )
        graph.validate()
        self.assertEqual(len(graph.states), 5)
        self.assertTrue(all(state.role == "lexical" for state in graph.states))
        self.assertTrue(np.isneginf(graph.transition_log_probs[0, 2]))

    @unittest.skipIf(graph_module is None, "HMM graph has not been implemented")
    def test_transition_arc_types_parameterize_and_normalize_allowed_edges(self) -> None:
        graph = graph_module.build_transcript_graph(
            ["啊"], {"啊": 0}, num_lexical_classes=1, data_level="character"
        )
        initial = graph_module.transition_parameters_from_graph(graph, num_states=25)
        self.assertEqual(initial.shape, (25, 3))
        changed = initial.copy()
        changed[0] = [0.8, 0.2, 0.0]
        updated = graph.with_transition_parameters(changed)
        self.assertAlmostEqual(float(np.exp(updated.transition_log_probs[0, 0])), 0.8)
        self.assertAlmostEqual(float(np.exp(updated.transition_log_probs[0, 1])), 0.2)
        self.assertAlmostEqual(float(np.exp(updated.transition_log_probs[0]).sum()), 1.0)
        self.assertEqual(updated.transition_state_ids[0], 0)


class DiagonalGMMTests(unittest.TestCase):
    def test_diagonal_gmm_and_forward_backward_are_available(self) -> None:
        self.assertIsNotNone(DiagonalGMM)
        self.assertTrue(callable(forward_backward))

    @unittest.skipIf(DiagonalGMM is None, "diagonal GMM has not been implemented")
    def test_single_gaussian_log_density_matches_closed_form(self) -> None:
        model = DiagonalGMM(
            weights=np.asarray([[1.0]], dtype=np.float64),
            means=np.asarray([[[0.0, 1.0]]], dtype=np.float64),
            variances=np.asarray([[[2.0, 4.0]]], dtype=np.float64),
        )
        value = np.asarray([[1.0, 3.0]], dtype=np.float64)
        actual = model.log_prob(value, state_ids=[0])[0, 0]
        expected = -0.5 * (2 * math.log(2 * math.pi) + math.log(2.0) + math.log(4.0) + 0.5 + 1.0)
        self.assertAlmostEqual(float(actual), expected, places=9)

    @unittest.skipIf(forward_backward is None, "forward-backward has not been implemented")
    def test_log_space_forward_backward_has_finite_likelihood_and_normalized_posteriors(self) -> None:
        transition = np.asarray([
            [math.log(0.5), math.log(0.5)],
            [-np.inf, math.log(0.5)],
        ])
        initial = np.asarray([0.0, -np.inf])
        final = np.asarray([-np.inf, math.log(0.5)])
        emission = np.log(np.asarray([[0.9, 0.1], [0.2, 0.8]], dtype=np.float64))
        result = forward_backward(emission, transition, initial, final)
        self.assertTrue(np.isfinite(result.log_likelihood))
        np.testing.assert_allclose(result.posterior.sum(axis=1), np.ones(2), atol=1e-10)
        self.assertEqual(result.posterior.shape, (2, 2))
        self.assertAlmostEqual(float(result.final_counts.sum()), 1.0)


if __name__ == "__main__":
    unittest.main()
