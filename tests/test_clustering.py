
import hashlib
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
    names_by_activity,
    get_valid_mask,
    FEATURE_COLUMNS,
    MODEL_PATH,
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

    def test_assignment_coverage(self):
        counts = self.predictions["cluster"].value_counts().to_dict()
        self.assertEqual(counts, {-1: 627, 0: 5240, 1: 3872})
        self.assertEqual(self.predictions.user_id.nunique(), 9739)

    def test_reordered_profiles(self):
        path = ROOT / "reports/user_clustering/cluster_profiles_median.csv"
        profiles = pd.read_csv(path).iloc[::-1].set_index("cluster")
        self.assertTrue(profiles.index.is_unique)
        data = self.df.set_index("user_id").join(
            self.predictions.set_index("user_id")[["cluster"]], validate="1:1"
        )
        actual = data.loc[data.cluster >= 0].groupby("cluster")
        self.assertEqual(set(actual.groups), set(profiles.index))
        for column in profiles.columns.difference(["users", "cluster_name"]):
            np.testing.assert_allclose(actual[column].median().sort_index(),
                                       profiles[column].sort_index(), atol=1e-12, rtol=1e-12)
        self.assertDictEqual(actual.size().to_dict(), profiles.users.to_dict())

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
        assigned = self.predictions.loc[self.valid_mask]
        medians = self.df.loc[self.valid_mask, "active_days"].groupby(
            assigned["cluster_name"]
        ).median()
        self.assertGreater(medians["Высокая активность"], medians["Низкая активность"])
        # Перестановка номеров KMeans должна сохранять смысл профилей.
        for low_id, high_id in ((0, 1), (1, 0)):
            names = names_by_activity(
                pd.Series([5, 7, 100, 114]), [low_id, low_id, high_id, high_id]
            )
            self.assertEqual(names[low_id], "Низкая активность")
            self.assertEqual(names[high_id], "Высокая активность")
        with self.assertRaises(ValueError):
            names_by_activity(pd.Series([6, 6]), [0, 1])

        unassigned = self.predictions.loc[~self.valid_mask, "cluster_name"]
        self.assertTrue(unassigned.eq("Недостаточно данных").all())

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

    def test_12_reference_predictions(self):
        columns = ["user_id", "cluster", "cluster_status", "cluster_name"]
        csv = self.predictions.sort_values("user_id").to_csv(
            index=False, columns=columns, lineterminator="\n"
        )
        digest = hashlib.sha256(csv.encode("utf-8")).hexdigest()
        reference = ROOT / "tests" / "fixtures" / "assignments-7f1992e.sha256"
        self.assertEqual(digest, reference.read_text().strip())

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