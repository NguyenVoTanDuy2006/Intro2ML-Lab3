"""Tests for embedded Baum–Welch, occupancy, mixture growth, and resume."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from lab3.chinese.hmm.graph import build_transcript_graph
from lab3.chinese.hmm.gmm import DiagonalGMM

try:
    from lab3.chinese.hmm import em as em_module
except ImportError:
    em_module = None


class EmbeddedEMTests(unittest.TestCase):
    def setUp(self) -> None:
        self.graph = build_transcript_graph(["啊"], {"啊": 0}, num_lexical_classes=1, data_level="character")
        self.features = np.asarray([
            [-1.2], [-0.8], [-0.4], [-0.1], [0.0], [0.2], [0.4], [0.8], [1.1], [1.4],
        ], dtype=np.float64)
        self.model = DiagonalGMM(
            weights=np.ones((5, 1), dtype=np.float64),
            means=np.zeros((5, 1, 1), dtype=np.float64),
            variances=np.ones((5, 1, 1), dtype=np.float64),
        )

    def test_baum_welch_and_growth_api_are_available(self) -> None:
        self.assertIsNotNone(em_module)
        self.assertTrue(callable(getattr(em_module, "embedded_baum_welch", None)))
        self.assertTrue(callable(getattr(em_module, "grow_mixtures", None)))

    @unittest.skipIf(em_module is None, "EM module has not been implemented")
    def test_embedded_baum_welch_returns_finite_likelihood_and_state_occupancy(self) -> None:
        sequence = em_module.TrainingSequence(self.features, self.graph)
        result = em_module.embedded_baum_welch(
            self.model, [sequence], max_iterations=2, variance_floor=0.001
        )
        self.assertEqual(result.iteration, 2)
        self.assertEqual(result.model.weights.shape, self.model.weights.shape)
        self.assertTrue(np.isfinite(result.log_likelihoods).all())
        self.assertTrue((result.state_occupancy > 0).all())
        self.assertTrue((result.model.variances >= 0.001).all())
        self.assertEqual(result.transition_parameters.shape, (self.model.num_states, 3))
        np.testing.assert_allclose(result.transition_parameters[:4].sum(axis=1), np.ones(4))
        self.assertAlmostEqual(float(result.transition_parameters[4].sum()), 1.0)

    @unittest.skipIf(em_module is None, "EM module has not been implemented")
    def test_em_resume_matches_uninterrupted_iterations_with_transition_state(self) -> None:
        sequence = em_module.TrainingSequence(self.features, self.graph)
        uninterrupted = em_module.embedded_baum_welch(
            self.model, [sequence], max_iterations=2
        )
        first = em_module.embedded_baum_welch(self.model, [sequence], max_iterations=1)
        resumed = em_module.embedded_baum_welch(
            first.model, [sequence], max_iterations=1,
            initial_transition_parameters=first.transition_parameters,
            prior_log_likelihoods=first.log_likelihoods,
        )
        self.assertEqual(resumed.iteration, 2)
        np.testing.assert_allclose(resumed.model.means, uninterrupted.model.means, atol=1e-10)
        np.testing.assert_allclose(
            resumed.transition_parameters, uninterrupted.transition_parameters, atol=1e-10
        )
        np.testing.assert_allclose(resumed.log_likelihoods, uninterrupted.log_likelihoods, atol=1e-10)

    @unittest.skipIf(em_module is None, "EM module has not been implemented")
    def test_mixture_growth_splits_only_supported_components_and_preserves_mass(self) -> None:
        grown, active = em_module.grow_mixtures(
            self.model, np.full((5, 1), 10.0), target_mixtures=2,
            min_component_occupancy=6.0, min_child_occupancy=3.0,
        )
        self.assertEqual(grown.num_mixtures, 2)
        np.testing.assert_allclose(grown.weights.sum(axis=1), np.ones(5))
        self.assertTrue((active == 2).all())
        self.assertTrue(np.all(grown.weights > 0))

        unsupported, active = em_module.grow_mixtures(
            self.model, np.full((5, 1), 2.0), target_mixtures=2,
            min_component_occupancy=6.0, min_child_occupancy=3.0,
        )
        self.assertTrue((active == 1).all())
        self.assertTrue((unsupported.weights[:, 1] == 0).all())

    @unittest.skipIf(em_module is None, "EM module has not been implemented")
    def test_checkpoint_roundtrip_resumes_only_compatible_data_and_config(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "m0-em.npz"
            checkpoint = em_module.EMCheckpoint(
                self.model, iteration=3, log_likelihoods=(-1.0, -0.8),
                data_hash="train-hash", config_hash="config-hash",
                transition_parameters=np.asarray([
                    [0.5, 0.5, 0.0], [0.5, 0.5, 0.0], [0.5, 0.5, 0.0],
                    [0.5, 0.5, 0.0], [0.5, 0.0, 0.5],
                ] + [[0.0, 0.0, 0.0]] * 20),
            )
            em_module.save_em_checkpoint(path, checkpoint)
            loaded = em_module.load_em_checkpoint(
                path, expected_data_hash="train-hash", expected_config_hash="config-hash"
            )
            self.assertEqual(loaded.iteration, 3)
            np.testing.assert_array_equal(loaded.model.means, self.model.means)
            np.testing.assert_array_equal(loaded.transition_parameters, checkpoint.transition_parameters)
            with self.assertRaises(em_module.EMError):
                em_module.load_em_checkpoint(
                    path, expected_data_hash="other-train", expected_config_hash="config-hash"
                )


if __name__ == "__main__":
    unittest.main()
