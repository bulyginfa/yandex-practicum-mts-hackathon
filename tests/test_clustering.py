
import sys
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.clustering import (
    predict_clusters,
    get_valid_mask,
    FEATURE_COLUMNS,
    MODEL_PATH,
    CLUSTER_NAMES,
)


DATA_DIR = ROOT / "data" / "processed"


class TestClustering(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df = pd.read_parquet(
            DATA_DIR / "user_features.parquet"
        )

        cls.model = joblib.load(MODEL_PATH)

        cls.predictions = predict_clusters(cls.df)

        cls.valid_mask = get_valid_mask(cls.df)

    def test_01_model_exists(self):
        self.assertTrue(MODEL_PATH.exists())

    def test_02_model_structure(self):
        self.assertEqual(
            self.model.named_steps["model"].n_clusters,
            2,
        )

        self.assertEqual(
            self.model.n_features_in_,
            len(FEATURE_COLUMNS),
        )

    def test_03_unique_users(self):
        self.assertTrue(
            self.df["user_id"].is_unique
        )
        self.assertTrue(
            self.predictions["user_id"].is_unique
        )

    def test_04_all_users_preserved(self):
        self.assertEqual(
            len(self.predictions),
            len(self.df),
        )

        self.assertListEqual(
            self.predictions["user_id"].tolist(),
            self.df["user_id"].tolist(),
        )

    def test_05_cluster_values(self):
        self.assertTrue(
            self.predictions["cluster"]
            .isin([-1, 0, 1]).all()
        )

    def test_06_valid_users(self):
        self.assertTrue(
            self.predictions.loc[
                self.valid_mask, "cluster"
            ].isin([0, 1]).all()
        )

    def test_07_invalid_users(self):
        self.assertTrue(
            (
                self.predictions.loc[
                    ~self.valid_mask, "cluster"
                ] == -1
            ).all()
        )

    def test_08_cluster_names(self):
        expected = (
            self.predictions["cluster"]
            .map(CLUSTER_NAMES)
        )

        pd.testing.assert_series_equal(
            self.predictions["cluster_name"],
            expected,
            check_names=False,
        )

    def test_09_single_prediction(self):
        sample = (
            self.df.loc[self.valid_mask]
            .head(1)
        )

        result = predict_clusters(sample)

        self.assertEqual(len(result), 1)
        self.assertIn(
            result["cluster"].iloc[0],
            [0, 1],
        )

    def test_10_missing_values(self):
        sample = (
            self.df.loc[self.valid_mask]
            .head(1).copy()
        )

        sample["mean_transition_km"] = np.nan

        result = predict_clusters(sample)

        self.assertEqual(
            result["cluster"].iloc[0], -1
        )

        self.assertEqual(
            result["cluster_status"].iloc[0],
            "insufficient_data",
        )

    def test_11_empty_input(self):
        empty = self.df.head(0)

        result = predict_clusters(empty)

        self.assertTrue(result.empty)

    def test_12_saved_predictions(self):
        saved = pd.read_parquet(
            DATA_DIR / "user_clusters.parquet"
        )

        pd.testing.assert_frame_equal(
            saved.reset_index(drop=True),
            self.predictions.reset_index(drop=True),
            check_dtype=False,
        )

    def test_13_reproducibility(self):
        X = self.df.loc[
            self.valid_mask, FEATURE_COLUMNS
        ]

        expected = self.model.predict(X)

        actual = self.predictions.loc[
            self.valid_mask, "cluster"
        ].to_numpy()

        np.testing.assert_array_equal(
            expected, actual
        )

    def test_14_invalid_ratio(self):
        sample = (
            self.df.loc[self.valid_mask]
            .head(1).copy()
        )

        sample["station_change_ratio"] = 1.5

        result = predict_clusters(sample)

        self.assertEqual(
            result["cluster"].iloc[0], -1
        )

    def test_15_negative_distance(self):
        sample = (
            self.df.loc[self.valid_mask]
            .head(1).copy()
        )

        sample["mean_transition_km"] = -10.0

        result = predict_clusters(sample)

        self.assertEqual(
            result["cluster"].iloc[0], -1
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)