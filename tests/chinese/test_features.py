"""Tests for HMM directional features and train-only streaming PCA."""

from __future__ import annotations

import unittest

try:
    import numpy as np
except ImportError:
    np = None

try:
    from lab3.chinese.data import features as features_module
except ImportError:
    features_module = None


class FeatureTests(unittest.TestCase):
    def test_feature_extractor_is_available(self) -> None:
        self.assertIsNotNone(features_module)
        self.assertTrue(callable(getattr(features_module, "directional_features", None)))

    @unittest.skipIf(np is None or features_module is None, "NumPy or feature module unavailable")
    def test_directional_features_are_finite_256d_and_deterministic(self) -> None:
        image = np.zeros((64, 32), dtype=np.float32)
        image[12:51, 9:12] = 1.0
        first = features_module.directional_features(image)
        second = features_module.directional_features(image)
        self.assertEqual(first.shape, (256,))
        self.assertEqual(first.dtype, np.float32)
        self.assertTrue(np.isfinite(first).all())
        np.testing.assert_array_equal(first, second)

    @unittest.skipIf(np is None or features_module is None, "NumPy or feature module unavailable")
    def test_streaming_pca_fits_only_supplied_batches_and_reduces_to_50d(self) -> None:
        values = np.random.default_rng(42).normal(size=(80, 256)).astype(np.float32)
        model = features_module.StreamingPCA.fit(
            (values[:23], values[23:]), fit_manifest_hash="train-hash", fit_split_role="train"
        )
        transformed = model.transform(values)
        self.assertEqual(model.n_samples, 80)
        self.assertEqual(model.mean.shape, (256,))
        self.assertEqual(model.components.shape, (50, 256))
        self.assertEqual(transformed.shape, (80, 50))
        self.assertTrue(np.isfinite(transformed).all())
        again = features_module.StreamingPCA.fit(
            (values,), fit_manifest_hash="train-hash", fit_split_role="train"
        )
        np.testing.assert_allclose(model.components, again.components, rtol=1e-5, atol=1e-6)

    @unittest.skipIf(np is None or features_module is None, "NumPy or feature module unavailable")
    def test_pca_rejects_empty_and_dimension_inconsistent_fit_data(self) -> None:
        with self.assertRaises(features_module.FeatureError):
            features_module.StreamingPCA.fit((), fit_manifest_hash="train", fit_split_role="train")
        with self.assertRaises(features_module.FeatureError):
            features_module.StreamingPCA.fit(
                (np.zeros((3, 256)), np.zeros((2, 255))),
                fit_manifest_hash="train", fit_split_role="train",
            )
        with self.assertRaises(features_module.FeatureError):
            features_module.StreamingPCA.fit(
                (np.zeros((3, 256)),), fit_manifest_hash="dev", fit_split_role="dev"
            )


if __name__ == "__main__":
    unittest.main()
