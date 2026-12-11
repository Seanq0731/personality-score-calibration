"""Tests use only newly generated toy arrays and temporary synthetic files."""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from compare_score_mappings import main
from src import evaluation
from src.calibration import macro_rmse, predict_method, ridge_predict
from src.data import checked_ids, generate_synthetic, load_development
from src.evaluation import compare_with_affine, metric_rows, trait_metrics
from src.settings import METHODS, OUTPUT_NAMES, SEED, TRAITS, SafeError


class SyntheticInputs(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.inputs = generate_synthetic(self.root / "inputs")

    def tearDown(self):
        self.temporary.cleanup()

    def test_deterministic_generation_and_refuse_overwrite(self):
        second = generate_synthetic(self.root / "second")
        for name in ("predictions.csv", "fusion_split.json", "synthetic_manifest.json"):
            self.assertEqual((self.inputs / name).read_bytes(), (second / name).read_bytes())
        with self.assertRaises(SafeError):
            generate_synthetic(self.inputs)

    def test_test_rows_excluded_and_development_float_arrays(self):
        x, y, audit = load_development(self.inputs)
        self.assertEqual(x.shape, (250, 5))
        self.assertEqual(y.shape, x.shape)
        self.assertEqual(x.dtype.kind, "f")
        self.assertEqual(audit["rows_excluded_outside_development"], 50)
        split = json.loads((self.inputs / "fusion_split.json").read_text())
        frame = pd.read_csv(self.inputs / "predictions.csv")
        frame.loc[frame.subject_id.isin(split["test_ids"]), frame.columns != "subject_id"] = 999
        frame.to_csv(self.inputs / "predictions.csv", index=False)
        changed_x, changed_y, _ = load_development(self.inputs)
        np.testing.assert_allclose(x, changed_x, atol=1e-9)
        np.testing.assert_allclose(y, changed_y, atol=1e-9)

    def test_duplicate_prediction_ids_rejected(self):
        frame = pd.read_csv(self.inputs / "predictions.csv")
        frame.loc[1, "subject_id"] = frame.loc[0, "subject_id"]
        frame.to_csv(self.inputs / "predictions.csv", index=False)
        with self.assertRaisesRegex(SafeError, "duplicate"):
            load_development(self.inputs)

    def test_split_overlap_rejected(self):
        path = self.inputs / "fusion_split.json"
        split = json.loads(path.read_text())
        split["test_ids"][0] = split["train_ids"][0]
        path.write_text(json.dumps(split))
        with self.assertRaisesRegex(SafeError, "overlap"):
            load_development(self.inputs)

    def test_nonfinite_development_case_excluded_consistently(self):
        frame = pd.read_csv(self.inputs / "predictions.csv")
        split = json.loads((self.inputs / "fusion_split.json").read_text())
        idx = frame.index[frame.subject_id.eq(split["train_ids"][0])][0]
        frame.loc[idx, f"pred_{TRAITS[0]}"] = np.nan
        frame.to_csv(self.inputs / "predictions.csv", index=False)
        x, y, audit = load_development(self.inputs)
        self.assertEqual(len(x), 249)
        self.assertEqual(len(y), 249)
        self.assertEqual(audit["development_rows_excluded_nonfinite"], 1)

    def test_identifier_normalization_catches_collision(self):
        with self.assertRaises(SafeError):
            checked_ids([" 1 ", 1])

    def test_end_to_end_aggregate_outputs_and_overwrite_protection(self):
        out = self.root / "report"
        with contextlib.redirect_stdout(io.StringIO()):
            main(["--input-dir", str(self.inputs), "--out-dir", str(out), "--bootstraps", "25"])
        self.assertEqual({p.name for p in out.iterdir()}, set(OUTPUT_NAMES))
        metrics = pd.read_csv(out / OUTPUT_NAMES[0])
        self.assertEqual(len(metrics), 7 * 6)
        self.assertNotIn("subject_id", metrics.columns)
        config = json.loads((out / OUTPUT_NAMES[3]).read_text())
        self.assertEqual(config["audit"]["eligible_development_cases"], 250)
        self.assertEqual(config["bootstrap_resamples"], 25)
        self.assertIn("synthetic", config["data_origin"])
        original_bytes = (out / OUTPUT_NAMES[0]).read_bytes()
        with self.assertRaises(SafeError):
            main(["--input-dir", str(self.inputs), "--out-dir", str(out)])
        self.assertEqual(original_bytes, (out / OUTPUT_NAMES[0]).read_bytes())


class CalibrationBehavior(unittest.TestCase):
    def test_affine_recovers_known_mapping_without_output_clipping(self):
        x = np.arange(50, dtype=float).reshape(10, 5)
        y = 2 * x + 10
        query = np.array([[150, 160, 170, 180, 190]], dtype=float)
        result = predict_method("affine", x, y, query, alpha=1)
        np.testing.assert_allclose(result, 2 * query + 10)
        self.assertTrue((result > 192).all())

    def test_ridge_prediction_invariant_to_unrelated_query_rows(self):
        rng = np.random.default_rng(18)
        x, y = rng.normal(size=(40, 5)), rng.normal(size=(40, 5))
        query = rng.normal(size=(1, 5))
        alone = ridge_predict(x, y, query, alpha=1)
        together = ridge_predict(x, y, np.vstack([query, np.full((1, 5), 1e8)]), alpha=1)
        np.testing.assert_allclose(alone, together[:1])

    def test_isotonic_monotonic_and_endpoint_behavior(self):
        x = np.tile(np.arange(10, dtype=float)[:, None], (1, 5))
        y = 2 * x + 20
        query = np.tile(np.array([-10, 1, 5, 9, 30], dtype=float)[:, None], (1, 5))
        result = predict_method("isotonic", x, y, query, alpha=1)
        self.assertTrue((np.diff(result, axis=0) >= 0).all())
        np.testing.assert_allclose(result[0], y[0])
        np.testing.assert_allclose(result[-1], y[-1])

    def test_macro_rmse_is_not_pooled_rmse(self):
        y = np.zeros((4, 5))
        p = np.tile([1, 2, 3, 4, 10], (4, 1))
        self.assertAlmostEqual(macro_rmse(y, p), 4)
        self.assertNotAlmostEqual(macro_rmse(y, p), np.sqrt(np.mean(p ** 2)))

    def test_undefined_correlations_have_contributing_trait_counts(self):
        y = np.tile(np.arange(10, dtype=float)[:, None], (1, 5))
        p = np.zeros_like(y)
        row = metric_rows(y, p, "train_mean")[-1]
        self.assertTrue(np.isnan(row["pearson"]))
        self.assertEqual(row["n_traits_pearson"], 0)
        self.assertEqual(row["n_traits_rmse"], 5)
        self.assertAlmostEqual(trait_metrics(y[:, 0], y[:, 0] + 3)["signed_bias"], 3)

    def test_outer_training_tuning_and_queries_are_separate(self):
        rng = np.random.default_rng(19)
        x = rng.uniform(30, 120, size=(60, 5))
        y = 0.8 * x + rng.normal(0, 3, size=x.shape)
        train_calls, prediction_calls = [], []
        original_tune, original_predict = evaluation.choose_ridge_alpha, evaluation.predict_method

        def tune(train_x, train_y, seed):
            train_calls.append(train_x.copy())
            return original_tune(train_x, train_y, seed)

        def predict(method, train_x, train_y, query, alpha):
            self.assertFalse(set(train_x[:, 0]) & set(query[:, 0]))
            prediction_calls.append((method, train_x.copy(), query.copy()))
            return original_predict(method, train_x, train_y, query, alpha)

        with patch.object(evaluation, "choose_ridge_alpha", side_effect=tune), \
             patch.object(evaluation, "predict_method", side_effect=predict), \
             contextlib.redirect_stdout(io.StringIO()):
            oof, folds, tuning = evaluation.evaluate(x, y)
        expected = list(KFold(5, shuffle=True, random_state=SEED).split(x))
        self.assertEqual(len(train_calls), 5)
        self.assertEqual(len(prediction_calls), 35)
        for i, (fit, check) in enumerate(expected):
            np.testing.assert_array_equal(train_calls[i], x[fit])
            for _, seen_train, seen_query in prediction_calls[i * 7:(i + 1) * 7]:
                np.testing.assert_array_equal(seen_train, x[fit])
                np.testing.assert_array_equal(seen_query, x[check])
        for method in METHODS:
            self.assertTrue(np.isfinite(oof[method]).all())
        comparison = compare_with_affine(y, oof, folds, bootstraps=25)
        reference = comparison.loc[comparison.method.eq("affine")].iloc[0]
        self.assertEqual(reference.approximate_ci_low, 0)
        self.assertEqual(reference.approximate_ci_high, 0)
        self.assertEqual(len(tuning), 5)


if __name__ == "__main__":
    unittest.main()
