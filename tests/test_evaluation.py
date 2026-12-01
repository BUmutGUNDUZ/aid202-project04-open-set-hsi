"""Check metrics and threshold calibration against hand-calculated results."""

import unittest
import numpy as np
from src.evaluation import calibrate_threshold, evaluate_open_set


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.scores = np.arange(20, dtype=float) / 100
        self.val_y = np.array([1, 2] * 10)
        self.arguments = dict(
            y_true=np.array([1, 1, 2, 2, 3, 3, 0], dtype=np.uint8),
            known_predictions=np.array([1, 2, 2, 2, 1, 2, 1], dtype=np.uint8),
            anomaly_scores=np.array([0.05, 0.08, 0.12, 0.25, 0.80, 0.15, np.nan]),
            known_classes=[1, 2], unknown_classes=[3], threshold=0.18,
        )

    def test_threshold_uses_known_validation_only(self):
        result = calibrate_threshold(self.scores, self.val_y, [1, 2])
        self.assertAlmostEqual(result["threshold"], 0.18)
        self.assertEqual(result["n_val_known"], 20)
        self.assertAlmostEqual(result["actual_val_false_rejection_rate"], 0.05)

    def test_ties_do_not_exceed_target_rejection(self):
        result = calibrate_threshold(np.ones(100), np.array([1, 2] * 50), [1, 2])
        self.assertEqual(result["actual_val_false_rejection_rate"], 0)

    def test_small_validation_set_can_reject_zero(self):
        result = calibrate_threshold(np.arange(10), np.array([1, 2] * 5), [1, 2])
        self.assertEqual(result["actual_val_false_rejection_rate"], 0)

    def test_unknown_validation_labels_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "Validation data contains"):
            calibrate_threshold([0.1, 0.2], [1, 3], [1, 2])

    def test_hand_calculated_metrics(self):
        result = evaluate_open_set(**self.arguments)
        self.assertAlmostEqual(result["auroc"], 7 / 8)
        self.assertAlmostEqual(result["known_macro_f1"], (2 / 3 + 1 / 2) / 2)
        self.assertAlmostEqual(result["closed_set_known_macro_f1"], (2 / 3 + 4 / 5) / 2)
        self.assertEqual(result["unknown_precision"], 0.5)
        self.assertEqual(result["unknown_recall"], 0.5)
        self.assertEqual(result["known_false_rejection_rate"], 0.25)
        self.assertEqual(result["n_test_unlabeled_ignored"], 1)
        self.assertEqual(result["n_test_known"], 4)
        self.assertEqual(result["n_test_unknown"], 2)
        self.assertEqual(result["n_known_rejected"], 1)

    def test_no_rejections(self):
        self.arguments["threshold"] = 1.0
        result = evaluate_open_set(**self.arguments)
        self.assertEqual(result["unknown_precision"], 0)
        self.assertEqual(result["unknown_recall"], 0)
        self.assertEqual(result["known_false_rejection_rate"], 0)
        self.assertAlmostEqual(result["known_macro_f1"], result["closed_set_known_macro_f1"])

    def test_nan_on_labeled_test_pixel_is_rejected(self):
        self.arguments["anomaly_scores"][0] = np.nan
        with self.assertRaisesRegex(ValueError, "NaN"):
            evaluate_open_set(**self.arguments)

    def test_overlapping_class_lists_are_rejected(self):
        self.arguments["unknown_classes"] = [2, 3]
        with self.assertRaisesRegex(ValueError, "must not overlap"):
            evaluate_open_set(**self.arguments)

    def test_missing_declared_class_is_rejected(self):
        self.arguments["known_classes"] = [1, 2, 4]
        with self.assertRaisesRegex(ValueError, "missing from the test set"):
            evaluate_open_set(**self.arguments)

    def test_mismatched_lengths_are_rejected(self):
        self.arguments["known_predictions"] = np.array([1])
        with self.assertRaisesRegex(ValueError, "the same length"):
            evaluate_open_set(**self.arguments)

    def test_pre_rejected_predictions_are_not_accepted_as_classifier_output(self):
        self.arguments["known_predictions"] = np.array([1, -1, 2, 2, 1, 2, 1])
        with self.assertRaisesRegex(ValueError, "only known-class"):
            evaluate_open_set(**self.arguments)

    def test_unlabeled_validation_pixel_is_ignored(self):
        result = calibrate_threshold([0.1, 0.2, np.nan], [1, 2, 0], [1, 2])
        self.assertEqual(result["n_val_known"], 2)


if __name__ == "__main__":
    unittest.main()
