"""Проверки двух моделей и правил Dashboard без выгрузки исходных данных."""

import unittest
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import polars as pl
from polars.testing import assert_frame_equal

from src.alerts import (
    ALERT_COLUMNS,
    DETAIL_COLUMNS,
    export_alerts,
    load_alerts,
    predict_alerts,
)
from src.outage_prediction import OutagePredictor, predict_outages


def sample_event():
    """Условный сигнал с двумя возможными объяснениями."""
    return pl.DataFrame(
        {
            "station_id": [12],
            "alert_time": [datetime(2014, 10, 4, 0, 0)],
            "split": ["test"],
            "time_sin": [0.0],
            "time_cos": [1.0],
            "is_weekend": [1],
            "unique_users_previous_2h": [4],
            "mean_load_previous_2h": [1.2],
            "starts_previous_2h": [4],
            "load_change_1h": [0.5],
            "usual_load_2h": [1.5],
            "usual_starts_1h": [0.5],
            "share_days_with_start_2h": [0.75],
            "active_share_28d": [0.8],
            "gap_p90_minutes_28d": [180.0],
            "history_coverage_pct": [95.0],
            "previous_alerts_28d": [1],
            "nearest_distance_km": [0.6],
            "active_neighbor_share": [0.8],
            "neighbor_load_2h": [1.2],
            "neighbor_load_change": [0.25],
            "users_seen_on_neighbors_share": [0.5],
            "network_session_starts_2h": [3100],
            "first_empty_slot": [datetime(2014, 10, 3, 22, 0)],
            "active_neighbors": [4],
            "nearby_neighbors": [5],
            "previous_users_seen_on_neighbors": [2],
            "previous_users_new_to_neighbors_2h": [1],
        }
    )


class TestOutagePrediction(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.predictor = OutagePredictor()
        cls.features = sample_event().drop(DETAIL_COLUMNS)

    def test_feature_order_and_future_values(self):
        expected = predict_outages(self.features)
        other = self.features.select(self.features.columns[::-1]).with_columns(
            remaining_minutes=pl.lit(None), is_long_outage=True, next_session_start=pl.lit(None)
        )
        actual = self.predictor.predict(other)
        assert_frame_equal(actual, expected, check_exact=True)
        self.assertNotIn("remaining_minutes", actual.columns)
        self.assertNotIn("is_long_outage", actual.columns)
        self.assertGreaterEqual(actual["predicted_remaining_minutes"].item(), 0)
        self.assertTrue(0 <= actual["long_outage_probability"].item() <= 1)

    def test_inclusive_threshold(self):
        # Решение на границе должно совпадать с правилом из outage_alerts.ipynb.
        threshold = self.predictor.threshold
        for risk, expected in [(np.nextafter(threshold, 0.0), False), (threshold, True)]:
            probabilities = np.array([[1 - risk, risk]])
            with patch.object(
                self.predictor.classifier, "predict_proba", return_value=probabilities
            ):
                row = self.predictor.predict(self.features).row(0, named=True)
            self.assertEqual(row["is_long_alert"], expected)
            self.assertEqual(row["severity"], "high" if expected else "normal")

    def test_invalid_inputs(self):
        for invalid in [
            self.features.drop("time_cos"),
            self.features.with_columns(time_sin=pl.lit(None)),
            self.features.with_columns(time_cos=float("nan")),
            self.features.with_columns(mean_load_previous_2h=float("inf")),
            self.features.with_columns(time_cos=pl.lit("один")),
            pl.concat([self.features, self.features]),
        ]:
            with self.subTest(columns=invalid.width), self.assertRaises(ValueError):
                self.predictor.predict(invalid)

    def test_empty_selection(self):
        empty = self.features.head(0)
        self.assertEqual(
            self.predictor.predict(empty).schema, self.predictor.predict(self.features).schema
        )
        self.assertTrue(self.predictor.predict(empty.to_pandas()).empty)


class TestOutageAlerts(unittest.TestCase):
    def setUp(self):
        self.event = sample_event()
        self.features = self.event.drop(DETAIL_COLUMNS)
        self.candidates = self.event.select("station_id", "alert_time", "split", *DETAIL_COLUMNS)

    def test_independent_reasons(self):
        for new, change, starts, shift, rare in [
            (1, 0.25, 0.5, True, True),
            (1, 0.25, 1.0, True, False),
            (0, 0.25, 0.5, False, True),
            (1, 0.0, 1.0, False, False),
        ]:
            event = self.event.with_columns(
                previous_users_new_to_neighbors_2h=new,
                neighbor_load_change=change,
                usual_starts_1h=starts,
            )
            row = predict_alerts(event).row(0, named=True)
            self.assertEqual(row["possible_shift"], shift)
            self.assertEqual(row["rare_starts"], rare)
            self.assertEqual("перераспределение нагрузки" in row["reason"], shift)
            self.assertEqual("мало подключений" in row["reason"], rare)
            self.assertEqual("Причина неясна" in row["reason"], not (shift or rare))

    def test_no_split_needed_for_inference(self):
        expected = predict_alerts(self.event)
        assert_frame_equal(predict_alerts(self.features.drop("split"), self.candidates), expected)
        assert_frame_equal(predict_alerts(self.features, self.candidates.drop("split")), expected)
        self.assertEqual(predict_alerts(self.event.drop("split"))["split"].item(), "inference")

    def test_pandas_preserves_index_and_inputs(self):
        features = self.features.to_pandas()
        features.index = pd.Index([27], name="event")
        source = features.copy()
        expected = predict_alerts(self.event).to_pandas()
        expected.index = source.index
        actual = predict_alerts(features, self.candidates.to_pandas())
        pd.testing.assert_frame_equal(actual, expected)
        pd.testing.assert_frame_equal(source, features)

    def test_empty_selection(self):
        empty = predict_alerts(self.features.head(0), self.candidates)
        self.assertTrue(empty.is_empty())
        self.assertEqual(empty.schema, predict_alerts(self.event).schema)
        self.assertTrue(predict_alerts(self.event.head(0).to_pandas()).empty)

    def test_missing_or_conflicting_details(self):
        time_ns = pl.col("alert_time").cast(pl.Datetime("ns"))
        for invalid in [
            self.candidates.head(0),
            pl.concat([self.candidates, self.candidates]),
            self.candidates.with_columns(split=pl.lit("val")),
            self.candidates.with_columns(
                alert_time=time_ns + pl.duration(nanoseconds=111, time_unit="ns")
            ),
            self.candidates.with_columns(
                alert_time=pl.col("alert_time").dt.replace_time_zone("UTC")
            ),
            self.candidates.with_columns(
                first_empty_slot=pl.col("first_empty_slot") + pl.duration(minutes=30)
            ),
            self.candidates.with_columns(active_neighbors=2),
            self.candidates.with_columns(active_neighbors=3),
            self.candidates.with_columns(previous_users_seen_on_neighbors=1),
            self.candidates.with_columns(previous_users_new_to_neighbors_2h=3),
        ]:
            with self.subTest(details=invalid.rows()), self.assertRaises(ValueError):
                predict_alerts(self.features, invalid)

    def test_export_and_read(self):
        # При демонстрации исключаем обучение и не передаём фактические ответы в интерфейс.
        training = self.event.with_columns(
            station_id=pl.lit(31, dtype=pl.Int64), split=pl.lit("train")
        )
        table = pl.concat([training, self.event])
        with TemporaryDirectory() as folder:
            source = Path(folder)
            destination = source / "processed"
            table.drop(DETAIL_COLUMNS).with_columns(remaining_minutes=44.0).write_parquet(
                source / "outage_features.parquet"
            )
            table.select(self.candidates.columns).write_parquet(
                source / "outage_candidates.parquet"
            )

            export_alerts(source, destination)
            inputs = pl.read_parquet(destination / "outage_alert_inputs.parquet")
            self.assertNotIn("remaining_minutes", inputs.columns)
            self.assertEqual(inputs.height, 1)
            path = destination / "outage_alerts.parquet"
            actual = load_alerts(path, station_id=12)
            self.assertEqual(actual.columns, ALERT_COLUMNS)
            assert_frame_equal(actual, predict_alerts(inputs), check_exact=True)
            self.assertTrue(load_alerts(path, station_id=31).is_empty())
            assert_frame_equal(
                load_alerts(path, high_only=True), actual.filter(pl.col("is_long_alert"))
            )

            with self.assertRaises(ValueError):
                export_alerts(source, source)
            with self.assertRaises(FileNotFoundError):
                load_alerts(source / "missing.parquet")
