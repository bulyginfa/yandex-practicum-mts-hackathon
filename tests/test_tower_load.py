import unittest

import numpy as np
import polars as pl

from src.tower_load import TowerLoadPredictor

try:
    import pandas as pd
except ModuleNotFoundError as exc:
    if exc.name != "pandas":
        raise
    pd = None


class TestTowerLoadPredictor(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        """Загрузка модели перед выполнением тестов."""

        cls.predictor = TowerLoadPredictor()

        cls.features = cls.predictor.feature_columns

        # Сформировала контрольные входные данные
        cls.row = dict.fromkeys(cls.features, 0.0)

        cls.row.update({
            "hour": 12,
            "half_hour_slot": 24,
            "day_of_week": 3,
            "is_weekend": 0,
            "latitude": 31.2,
            "longitude": 121.5,
            "inside_region": 1,
            "lag_1": 1.0,
            "lag_2": 0.5
        })

        second_row = {
            **cls.row,
            "lag_1": 2.0
        }

        cls.data = pl.DataFrame([
            cls.row,
            second_row
        ])

    def test_model_info(self):
        info = self.predictor.get_model_info()

        self.assertEqual(info["model"], "LightGBM")
        self.assertEqual(info["task"], "tower_load")
        self.assertEqual(info["target"], "avg_concurrent_users")
        self.assertEqual(info["feature_count"], 23)
        self.assertEqual(info["tree_count"], 200)
        self.assertEqual(info["forecast_horizon_minutes"], 30)

    def test_feature_consistency(self):
        self.assertEqual(
            self.predictor.model.feature_name(),
            self.features
        )

        self.assertEqual(
            self.predictor.feature_config["features"],
            self.features
        )

    def test_prepare_features(self):
        X = self.predictor.prepare_features(self.data)

        self.assertEqual(X.shape, (2, 23))
        self.assertEqual(X.dtype, np.dtype("float32"))
        self.assertTrue(np.isfinite(X).all())

    def test_batch_prediction(self):
        predictions = self.predictor.predict(self.data)

        self.assertEqual(predictions.shape, (2,))
        self.assertTrue(np.isfinite(predictions).all())
        self.assertTrue((predictions >= 0).all())

    def test_reference_prediction(self):
        X = self.data.select(
            [
                pl.col(column).cast(pl.Float32)
                for column in self.features
            ]
        ).to_numpy()

        expected = np.maximum(
            self.predictor.model.predict(X),
            0.0
        )

        actual = self.predictor.predict(self.data)

        np.testing.assert_array_equal(actual, expected)

    def test_single_prediction(self):
        result = self.predictor.predict_one(self.row)

        expected = self.predictor.predict(self.data)[0]

        self.assertAlmostEqual(
            result["predicted_avg_concurrent_users"],
            expected,
            places=12
        )

    def test_dict_input(self):
        expected = self.predictor.predict(self.data.head(1))
        actual = self.predictor.predict(self.row)

        np.testing.assert_array_equal(actual, expected)

    @unittest.skipIf(pd is None, "Pandas is not installed")
    def test_pandas_input(self):
        pandas_data = pd.DataFrame(
            self.data.to_dicts()
        )

        expected = self.predictor.predict(self.data)
        actual = self.predictor.predict(pandas_data)

        np.testing.assert_array_equal(actual, expected)

    def test_feature_order(self):
        reordered = self.data.select(
            self.data.columns[::-1]
        )

        np.testing.assert_array_equal(
            self.predictor.predict(reordered),
            self.predictor.predict(self.data)
        )

    def test_extra_columns(self):
        extended = self.data.with_columns(
            pl.lit(999).alias("extra_column")
        )

        np.testing.assert_array_equal(
            self.predictor.predict(extended),
            self.predictor.predict(self.data)
        )

    def test_empty_input(self):
        predictions = self.predictor.predict(
            self.data.head(0)
        )

        self.assertEqual(predictions.shape, (0,))

    def test_missing_feature(self):
        incomplete = self.data.drop("lag_1")

        with self.assertRaises(ValueError):
            self.predictor.predict(incomplete)

    def test_invalid_values(self):
        for value in [None, np.nan, np.inf, -np.inf]:

            with self.subTest(value=value):

                invalid = self.data.with_columns(
                    pl.lit(
                        value,
                        dtype=pl.Float64
                    ).alias("lag_1")
                )

                with self.assertRaises(ValueError):
                    self.predictor.predict(invalid)

    def test_invalid_input_type(self):
        with self.assertRaises(TypeError):
            self.predictor.predict([1, 2, 3])

    def test_invalid_single_prediction(self):
        with self.assertRaises(ValueError):
            self.predictor.predict_one(self.data)

        with self.assertRaises(ValueError):
            self.predictor.predict_one(self.data.head(0))


if __name__ == "__main__":
    unittest.main()
