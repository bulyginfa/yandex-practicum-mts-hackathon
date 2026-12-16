"""Сравнение расчёта Dashboard с выгрузкой и результатами ноутбуков."""

import unittest
from datetime import datetime

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal

from src.alerts import DETAIL_COLUMNS, load_alerts, predict_alerts
from src.outage_paths import DATA_DIR, NOTEBOOK_DIR, OUTAGES_DIR
from src.outage_prediction import OutagePredictor

KEYS = ["station_id", "alert_time"]


class TestDashboardFiles(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        inputs_path = DATA_DIR / "outage_alert_inputs.parquet"
        alerts_path = DATA_DIR / "outage_alerts.parquet"
        # В Git данные не публикуются, в комплекте Dashboard должны быть оба файла.
        if not inputs_path.is_file() and not alerts_path.is_file():
            raise unittest.SkipTest("Нет локальной выгрузки Dashboard")
        cls.inputs = pl.read_parquet(inputs_path)
        cls.expected = load_alerts(alerts_path)

    def test_dashboard_inputs_match_ready_alerts(self):
        inputs, expected = self.inputs, self.expected
        self.assertNotIn("remaining_minutes", inputs.columns)
        self.assertNotIn("is_long_outage", inputs.columns)
        self.assertEqual(inputs.height, 631)
        self.assertEqual(expected["is_long_alert"].sum(), 125)
        self.assertEqual(expected.filter(pl.col("split") == "test")["is_long_alert"].sum(), 81)
        assert_frame_equal(predict_alerts(inputs), expected, check_exact=True)

        priority = load_alerts(station_id=753, high_only=True)
        self.assertEqual(priority.height, 2)
        self.assertTrue(priority["is_long_alert"].all())

    def test_classifier_threshold_in_saved_model(self):
        predictor = OutagePredictor()
        values = self.inputs.select(predictor.feature_columns).to_numpy()
        decisions = predictor.classifier.predict(values)
        actual = predictor.predict(self.inputs)
        np.testing.assert_array_equal(decisions, actual["is_long_alert"].to_numpy())
        boundary = self.expected.filter(
            pl.col("long_outage_probability") == OutagePredictor().threshold
        )
        self.assertEqual(boundary.height, 1)
        self.assertTrue(boundary["is_long_alert"].item())

    def test_single_event_station_753(self):
        # Приоритет проверки и возможное перераспределение нагрузки независимы.
        for moment, severity, shift, minutes, risk in [
            (datetime(2014, 10, 24, 1), "high", False, 80.7899047981, 0.2183579442),
            (datetime(2014, 11, 15, 19), "normal", True, 51.0373236992, 0.0788066845),
        ]:
            with self.subTest(moment=moment):
                mask = (pl.col("station_id") == 753) & (pl.col("alert_time") == moment)
                event = self.inputs.filter(mask)
                features = event.drop(DETAIL_COLUMNS)
                candidates = event.select(*KEYS, "split", *DETAIL_COLUMNS)
                actual = predict_alerts(features, candidates)
                assert_frame_equal(actual, self.expected.filter(mask), check_exact=True)
                self.assertEqual(actual["severity"].item(), severity)
                self.assertEqual(actual["possible_shift"].item(), shift)
                self.assertAlmostEqual(actual["predicted_remaining_minutes"].item(), minutes)
                self.assertAlmostEqual(actual["long_outage_probability"].item(), risk)


class TestOutageParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not NOTEBOOK_DIR.is_dir():
            raise unittest.SkipTest("Нет локальных результатов ноутбуков")
        cls.features = pl.read_parquet(NOTEBOOK_DIR / "outage_features.parquet").filter(
            pl.col("split").is_in(["val", "test"])
        )
        cls.candidates = pl.read_parquet(OUTAGES_DIR / "outage_candidates.parquet")
        cls.expected = pl.read_parquet(NOTEBOOK_DIR / "outage_alerts.parquet")
        cls.predictions_path = NOTEBOOK_DIR / "outage_predictions.parquet"
        # Меняем порядок событий, чтобы выявить объединение по позиции строки.
        cls.features = cls.features.reverse()
        cls.actual = predict_alerts(cls.features, cls.candidates)

    def test_detector_gap_in_history_and_dashboard(self):
        # 12 октября в 23:00 число окончаний сессий упало по всей сети.
        # Для № 1923 на следующий день к полудню остаётся 19 стартов за 21 получас.
        gaps = pl.read_parquet(OUTAGES_DIR / "outage_network_gaps.parquet")
        self.assertEqual(gaps["interval_start"].n_unique(), 46)
        self.assertIn(datetime(2014, 10, 12, 23), gaps["interval_start"].to_list())
        event = (pl.col("station_id") == 1923) & (pl.col("alert_time") == datetime(2014, 10, 13, 12))
        value = "hist_starts_per_hour_before_gap"
        self.assertAlmostEqual(self.features.filter(event)[value].item(), 2 * 19 / 21, places=6)
        inputs_path = DATA_DIR / "outage_alert_inputs.parquet"
        if inputs_path.is_file():
            saved = pl.read_parquet(inputs_path).filter(event)
            self.assertEqual(saved[value].item(), self.features.filter(event)[value].item())

    def test_notebook_alerts(self):
        assert_frame_equal(self.actual.select(KEYS), self.features.select(KEYS))
        for split, count in [("val", 231), ("test", 400)]:
            with self.subTest(split=split):
                mask = pl.col("split") == split
                expected = self.expected.filter(mask).sort(KEYS)
                actual = self.actual.filter(mask).sort(KEYS)
                self.assertEqual(expected.select(KEYS).n_unique(), count)
                self.assertEqual(actual.height, count)
                assert_frame_equal(actual, expected, check_exact=True)

    def test_notebook_minutes(self):
        if not self.predictions_path.is_file():
            self.skipTest("Нет эталонной таблицы прогнозов длительности")
        columns = KEYS + ["split", "predicted_remaining_minutes"]
        expected = pl.read_parquet(self.predictions_path, columns=columns)
        actual = self.actual.select(columns)
        assert_frame_equal(actual.sort(KEYS), expected.sort(KEYS), check_exact=True)
