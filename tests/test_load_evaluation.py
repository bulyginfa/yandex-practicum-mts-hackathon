"""Лаги берутся из той же станции и из строго заданного получаса."""

import unittest
from datetime import datetime, timedelta

import polars as pl

from src.load_evaluation import expected_lags, validate_lags


class LagTest(unittest.TestCase):
    def setUp(self):
        day = datetime(2014, 9, 30)
        self.history = pl.DataFrame({
            "station_id": [1500] * 50,
            "interval_start": [day + timedelta(minutes=30 * i) for i in range(50)],
            "avg_concurrent_users": list(range(50)),
        })
        self.features = self.history.tail(2).select("station_id", "interval_start").with_columns(
            pl.Series("lag_1", [47, 48]), pl.Series("lag_48", [0, 1])
        )

    def test_lag_crosses_month(self):
        validate_lags(self.history.reverse(), self.features)
        for history in (self.history.filter(pl.col("avg_concurrent_users") != 23),
                        self.history.with_columns(pl.lit(1501).alias("station_id")),
                        pl.concat([self.history, self.history.head(1)])):
            with self.assertRaises(ValueError):
                validate_lags(history, self.features)
        with self.assertRaises(ValueError):
            validate_lags(self.history, self.features.with_columns(pl.col("lag_48") + 1))

    def test_future_load(self):
        earlier = expected_lags(self.history).tail(2)
        future = self.history.clone()
        future[-1, "avg_concurrent_users"] = 10000
        self.assertTrue(earlier.equals(expected_lags(future).tail(2)))
        self.assertEqual(earlier["lag_48"].to_list(), [0, 1])
