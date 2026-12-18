"""Проверки ансамбля и правил Dashboard без внешних файлов."""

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
    prepare_alert_inputs,
    load_alerts,
    predict_alerts,
)
from src.outage_prediction import OutagePredictor, predict_outages


def sample_event():
    """Сигнал станции № 701 с двумя возможными объяснениями, без фактического исхода."""
    return pl.DataFrame(
        {
            "station_id": [701],
            "alert_time": [datetime(2014, 10, 6, 0, 0)],
            "split": ["test"],
            "time_sin": [0.0],
            "time_cos": [1.0],
            "is_weekend": [0],
            "unique_users_previous_2h": [4],
            "mean_load_previous_2h": [2.05],
            "starts_previous_2h": [1],
            "load_change_1h": [-1.8977777777777776],
            "usual_load_2h": [1.3299479166666668],
            "usual_starts_1h": [0.65],
            "share_days_with_start_2h": [0.85],
            "active_share_28d": [0.8162202380952381],
            "gap_p90_minutes_28d": [180.0],
            "history_coverage_pct": [93.75],
            "previous_alerts_28d": [2],
            "nearest_distance_km": [0.8272587207753187],
            "active_neighbor_share": [0.8],
            "neighbor_load_2h": [0.6681944444444444],
            "neighbor_load_change": [0.1244722222222222],
            "users_seen_on_neighbors_share": [0.5],
            "network_session_starts_2h": [2487],
            "hist_mean_starts_1h": [0.6785714030265808],
            "hist_mean_starts_4h": [2.3214285373687744],
            "hist_no_start_share_1h": [0.42857142857142855],
            "hist_no_start_share_4h": [0.07142857142857142],
            "hist_same_type_no_start_share_4h": [0.1],
            "hist_recent_no_start_share_4h": [0.14285714285714285],
            "hist_mean_wait_min": [79.28571428571429],
            "hist_median_wait_min": [45.0],
            "hist_p90_wait_min": [162.00000000000006],
            "hist_same_type_mean_wait_min": [81.0],
            "hist_recent_mean_wait_min": [126.42857142857143],
            "hist_recent_start_ratio": [0.903225839138031],
            "hist_starts_per_hour_before_gap": [1.0909091234207153],
            "hist_last_start_age_min": [240.0],
            "hist_before_load_ratio": [1.1624860763549805],
            "hist_usual_load_4h": [1.0741617679595947],
            "neighbor_starts_per_station_2h": [2.4000000953674316],
            "neighbor_start_ratio": [0.9470752477645874],
            "neighbor_load_ratio": [0.9434177875518799],
            "neighbor_peak_load_ratio": [1.7402082681655884],
            "neighbor_usual_load_vs_station": [0.7065407633781433],
            "first_empty_slot": [datetime(2014, 10, 5, 22, 0)],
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

    def test_blend_uses_both_time_models_and_separate_classifier(self):
        predictor = self.predictor
        self.assertEqual(len(predictor.feature_columns), 41)
        self.assertEqual(predictor.threshold, 0.13990805998196731)
        x = self.features.select(predictor.feature_columns).to_pandas()
        regression = predictor.regressor.predict(x)[0]
        median = predictor.hazard.predict(x, predictor.settings["long_threshold_minutes"])[0][0]
        self.assertAlmostEqual(regression, 113.89528751341433)
        self.assertAlmostEqual(median, 159.20901187163403)
        result = predictor.predict(self.features).row(0, named=True)
        self.assertAlmostEqual(result["predicted_remaining_minutes"], (regression + median) / 2)
        self.assertAlmostEqual(result["long_outage_probability"], 0.36160144545867384)

    def test_missing_history_is_rejected(self):
        basic = self.features.select(
            "station_id", "alert_time", "split", *self.predictor.feature_columns[:20]
        )
        with self.assertRaises(ValueError):
            predict_outages(basic)
        with self.assertRaises(ValueError):
            self.predictor.predict(self.features.drop("hist_mean_wait_min"))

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

    def test_priority_boundary(self):
        from src.outage_prediction import corrected, raw_threshold

        self.assertGreaterEqual(corrected(raw_threshold(0.5, 3), 3), 0.5)
        self.assertLess(corrected(np.nextafter(0.75, 0), 3), 0.5)

    def test_inclusive_threshold(self):
        predictor = self.predictor
        threshold = predictor.threshold
        for risk, expected in [(np.nextafter(threshold, 0.0), False), (threshold, True)]:
            probabilities = np.array([[1 - risk, risk]])
            with patch.object(predictor.classifier, "predict_proba", return_value=probabilities):
                row = predictor.predict(self.features).row(0, named=True)
            self.assertEqual(row["is_long_alert"], expected)
            self.assertEqual(row["severity"], "high" if expected else "normal")

    def test_invalid_inputs(self):
        for invalid in [
            self.features.drop("time_cos"),
            self.features.with_columns(time_sin=pl.lit(None)),
            self.features.with_columns(time_cos=float("nan")),
            self.features.with_columns(mean_load_previous_2h=float("inf")),
            self.features.with_columns(time_cos=pl.lit("один")),
            self.features.with_columns(alert_time=pl.col("alert_time") + pl.duration(minutes=1)),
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

    def test_prepare_and_read(self):
        features = self.features.with_columns(remaining_minutes=44.0)
        inputs = prepare_alert_inputs(features, self.candidates, OutagePredictor().feature_columns)
        self.assertNotIn("remaining_minutes", inputs.columns)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "outage_alerts.parquet"
            predict_alerts(inputs).write_parquet(path)
            actual = load_alerts(path, station_id=701)
            self.assertEqual(actual.columns, ALERT_COLUMNS)
            assert_frame_equal(actual, predict_alerts(self.event), check_exact=True)
            self.assertTrue(load_alerts(path, station_id=31).is_empty())
            assert_frame_equal(
                load_alerts(path, high_only=True), actual.filter(pl.col("is_long_alert"))
            )
            with self.assertRaisesRegex(FileNotFoundError, "README_outages.md") as error:
                load_alerts(Path(folder) / "missing.parquet")
            self.assertNotIn("train_outage", str(error.exception))

    def test_existing_bundle_rejects_replacement_inputs(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            destination = root / "data/processed"
            destination.mkdir(parents=True)
            manifest = destination / "outage_manifest.json"
            manifest.write_text("{}")
            with self.assertRaisesRegex(ValueError, "--output-dir") as error:
                export_alerts(root / "other", destination, model_dir=root / "models/outage")
            self.assertNotIn("train_outage", str(error.exception))
            self.assertEqual(manifest.read_text(), "{}")

    def test_export_rejects_features_outside_notebooks(self):
        with TemporaryDirectory() as folder:
            source = Path(folder)
            (source / "notebooks").mkdir()
            self.features.write_parquet(source / "outage_features.parquet")
            self.candidates.write_parquet(source / "outage_candidates.parquet")
            with self.assertRaises(FileNotFoundError) as error:
                export_alerts(source, source / "processed")
            expected = Path("notebooks") / "outage_features.parquet"
            self.assertIn(str(expected), str(error.exception))

    def test_export_uses_only_validation_and_test(self):
        training = self.event.with_columns(
            station_id=pl.lit(31, dtype=pl.Int64), split=pl.lit("train")
        )
        table = pl.concat([training, self.event])
        with TemporaryDirectory() as folder:
            source = Path(folder)
            destination = source / "processed"
            notebooks = source / "notebooks"
            notebooks.mkdir()
            table.drop(DETAIL_COLUMNS).with_columns(remaining_minutes=44.0).write_parquet(
                notebooks / "outage_features.parquet"
            )
            table.select(self.candidates.columns).write_parquet(
                source / "outage_candidates.parquet"
            )
            export_alerts(source, destination)
            inputs = pl.read_parquet(destination / "outage_alert_inputs.parquet")
            self.assertNotIn("remaining_minutes", inputs.columns)
            self.assertEqual(inputs.height, 1)
            assert_frame_equal(
                load_alerts(destination / "outage_alerts.parquet"), predict_alerts(self.event)
            )
            with self.assertRaises(ValueError):
                export_alerts(source, source)
            with self.assertRaises(ValueError):
                export_alerts(source, notebooks)
