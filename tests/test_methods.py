"""Check method mathematics, input constraints, and invariance on synthetic data."""

import unittest

import numpy as np
from sklearn.exceptions import NotFittedError

from src.methods import PCADetector, MahalanobisDetector, WeightedScoreCombiner


class PCATests(unittest.TestCase):
    def setUp(self):
        self.X = np.array([[-2., 0.], [-1., 0.], [1., 0.], [2., 0.]])
        self.y = np.array([1, 1, 2, 2])

    def test_hand_calculated_reconstruction_error(self):
        model = PCADetector(n_components=1, standardize=False).fit(self.X, self.y)
        np.testing.assert_allclose(model.score([[0, 0], [0, 2], [4, 0]]), [0, 2, 0], atol=1e-12)

    def test_variance_target_selects_one_component_on_line(self):
        model = PCADetector(n_components=0.95).fit(self.X, self.y)
        self.assertEqual(model.n_components_, 1)

    def test_all_features_and_invalid_components_are_rejected(self):
        for value in [0, 2, 10, True, 1.0, np.nan]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                PCADetector(n_components=value).fit(self.X, self.y)
        square = np.array([[-1., -1.], [-1., 1.], [1., -1.], [1., 1.]])
        with self.assertRaisesRegex(ValueError, 'retains all features'):
            PCADetector(n_components=0.99).fit(square, self.y)

    def test_uint16_spectra_are_subtracted_as_float(self):
        X = np.array([[100, 100], [110, 100], [120, 100], [130, 100]], dtype=np.uint16)
        model = PCADetector(1, standardize=False).fit(X, self.y)
        np.testing.assert_allclose(model.score(np.array([[100, 90]], dtype=np.uint16)), [50])


class MahalanobisTests(unittest.TestCase):
    def test_distance_is_zero_at_center_and_grows_away(self):
        X = np.array([[-2., 0.], [-1., 1.], [1., -1.], [2., 0.]])
        model = MahalanobisDetector(standardize=False).fit(X, [1, 1, 2, 2])
        scores = model.score([[0, 0], [1, 0], [2, 0]])
        self.assertAlmostEqual(scores[0], 0)
        self.assertAlmostEqual(scores[2], 4 * scores[1])
        difference = np.array([1., 0.]) - model.locations_[0]
        expected = difference @ np.linalg.solve(model.covariances_[0], difference)
        self.assertAlmostEqual(scores[1], expected)

    def test_103_bands_with_only_80_training_examples(self):
        rng = np.random.default_rng(17)
        X = rng.normal(size=(80, 103))
        y = np.repeat(np.arange(1, 9), 10)
        for mode in ['global', 'classwise']:
            with self.subTest(mode=mode):
                model = MahalanobisDetector(mode=mode).fit(X, y)
                scores = model.score(rng.normal(size=(5, 103)))
                self.assertEqual(scores.shape, (5,))
                self.assertTrue(np.isfinite(scores).all())
                self.assertTrue((scores >= 0).all())

    def test_classwise_and_global_definitions_differ(self):
        X = np.array([[-11., -1.], [-9., 1.], [9., -1.], [11., 1.]])
        y = [1, 1, 2, 2]
        global_model = MahalanobisDetector(standardize=False).fit(X, y)
        class_model = MahalanobisDetector(mode='classwise', standardize=False).fit(X, y)
        self.assertAlmostEqual(global_model.score([[0, 0]])[0], 0)
        self.assertAlmostEqual(class_model.score([[-10, 0]])[0], 0)
        self.assertGreater(class_model.score([[0, 0]])[0], 0)

    def test_degenerate_class_and_invalid_options_are_rejected(self):
        X = np.array([[0., 0.], [1., 1.], [2., 2.]])
        for kwargs in [dict(mode='bad'), dict(ridge=0), dict(ridge=np.nan)]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                MahalanobisDetector(**kwargs).fit(X, [1, 1, 2])
        with self.assertRaisesRegex(ValueError, 'at least two'):
            MahalanobisDetector(mode='classwise').fit(X, [1, 1, 2])


class SharedDetectorTests(unittest.TestCase):
    def test_score_does_not_refit_or_depend_on_test_batch(self):
        rng = np.random.default_rng(7)
        X = rng.normal(size=(12, 4))
        y = np.array([1, 2] * 6)
        query = np.array([[2., 3., -4., 1.]])
        for model in [PCADetector(2), MahalanobisDetector(), MahalanobisDetector(mode='classwise')]:
            with self.subTest(model=model):
                original = X.copy()
                model.fit(X, y)
                mean = model.scaler_.mean_.copy()
                single = model.score(query)
                batched = model.score(np.vstack([query, np.full((3, 4), 1e6)]))
                np.testing.assert_allclose(single, batched[:1], rtol=1e-10, atol=1e-10)
                np.testing.assert_array_equal(model.scaler_.mean_, mean)
                np.testing.assert_array_equal(X, original)

    def test_invalid_training_and_scoring_inputs(self):
        X = np.array([[0., 1.], [1., 0.], [2., 1.], [3., 0.]])
        for constructor in [lambda: PCADetector(1), MahalanobisDetector]:
            with self.subTest(constructor=constructor):
                with self.assertRaises(NotFittedError):
                    constructor().score(X)
                for labels in [[0, 1, 1, 1], [1, 2], [1., 1., 2., 2.]]:
                    with self.assertRaises(ValueError):
                        constructor().fit(X, labels)
                with self.assertRaises(ValueError):
                    constructor().fit(np.ones((4, 2)), [1, 1, 2, 2])
                with self.assertRaises(ValueError):
                    constructor().fit([[0, np.nan], [1, 2]], [1, 2])
                fitted = constructor().fit(X, [1, 1, 2, 2])
                for query in [[], [[1, 2, 3]], [[1, np.inf]], [[1, np.nan]]]:
                    with self.assertRaises(ValueError):
                        fitted.score(query)


class CombinerTests(unittest.TestCase):
    def test_hand_calculated_normalized_combination(self):
        model = WeightedScoreCombiner(centroid_weight=0.25).fit([0, 2], [0, 4])
        # Means (1, 2), standard deviations (1, 2); normalized scores (2, 1).
        np.testing.assert_allclose(model.score([3], [4]), [1.25])

    def test_scale_changes_cancel_after_reference_normalization(self):
        first = WeightedScoreCombiner().fit([1, 2, 4], [10, 30, 50])
        second = WeightedScoreCombiner().fit([100, 200, 400], [1, 3, 5])
        np.testing.assert_allclose(first.score([3], [40]), second.score([300], [4]))

    def test_no_normalization_and_endpoint_weights(self):
        for weight, expected in [(0., [5, 6]), (1., [3, 4]), (0.5, [4, 5])]:
            model = WeightedScoreCombiner(weight, normalization='none').fit([1, 2], [1, 2])
            np.testing.assert_allclose(model.score([3, 4], [5, 6]), expected)

    def test_constant_component_is_finite_and_reported(self):
        model = WeightedScoreCombiner().fit([2, 2], [4, 4])
        np.testing.assert_array_equal(model.constant_components_, [True, True])
        np.testing.assert_allclose(model.score([2, 4], [4, 6]), [0, 2])

    def test_reference_is_not_changed_by_test_scores(self):
        model = WeightedScoreCombiner().fit([1, 2, 4], [10, 20, 40])
        means = model.scaler_.mean_.copy()
        alone = model.score([2], [20])
        together = model.score([2, 10000], [20, 100000])
        np.testing.assert_allclose(alone, together[:1])
        np.testing.assert_array_equal(model.scaler_.mean_, means)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(NotFittedError):
            WeightedScoreCombiner().score([1], [1])
        for kwargs in [dict(centroid_weight=-1), dict(centroid_weight=np.nan), dict(normalization='bad')]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                WeightedScoreCombiner(**kwargs).fit([1, 2], [1, 2])
        for a, b in [([1], [1]), ([1, 2], [1]), ([1, np.nan], [1, 2]), ([[1, 2]], [1, 2])]:
            with self.subTest(a=a, b=b), self.assertRaises(ValueError):
                WeightedScoreCombiner().fit(a, b)


class IntegrationTests(unittest.TestCase):
    def test_centroid_adapter_uses_retained_pca_coordinates(self):
        from examples.methods_example import _demo_centroid_scores

        X = np.array([[-2., 0.], [-1., 0.], [1., 0.], [2., 0.]])
        y = np.array([1, 1, 2, 2])
        pca = PCADetector(1, standardize=False).fit(X, y)
        queries = np.array([[0., 0.], [0., 100.]])
        val_scores, test_scores = _demo_centroid_scores(pca, X, y, queries, queries)
        # Residual direction changes PCA error but not distance in retained space.
        np.testing.assert_allclose(val_scores, [1.5, 1.5])
        np.testing.assert_allclose(test_scores, val_scores)
        np.testing.assert_allclose(pca.score(queries), [0, 5000])

    def test_all_methods_connect_to_existing_evaluation(self):
        from examples.methods_example import run_demo

        rows = run_demo()
        self.assertEqual({row['method'] for row in rows}, {
            'rf_confidence', 'demo_centroid', 'pca', 'mahalanobis_global', 'combined'})
        for row in rows:
            with self.subTest(method=row['method']):
                self.assertEqual(row['n_train'], 80)
                self.assertEqual(row['n_val_known'], 800)
                self.assertEqual(row['validation_per_class'], 100)
                self.assertEqual(row['rf_n_estimators'], 100)
                self.assertEqual(row['pca_variance_target'], 0.95)
                self.assertGreater(row['pca_n_components'], 0)
                self.assertLess(row['pca_n_components'], 103)
                self.assertEqual(row['centroid_space'], 'standardized_pca')
                self.assertEqual(row['rx_mode'], 'global')
                self.assertEqual(row['centroid_weight'], 0.5)
                self.assertEqual(row['score_normalization'], 'zscore')
                self.assertEqual(row['n_test_known'], 80)
                self.assertEqual(row['n_test_unknown'], 20)
                self.assertLessEqual(row['actual_val_false_rejection_rate'], 0.05)
                for metric in ['auroc', 'known_macro_f1', 'unknown_precision',
                               'unknown_recall', 'known_false_rejection_rate']:
                    self.assertTrue(0 <= row[metric] <= 1)
        # All rejection methods use the same underlying RF predictions.
        self.assertEqual(len({row['closed_set_known_macro_f1'] for row in rows}), 1)


if __name__ == '__main__':
    unittest.main()
