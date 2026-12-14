"""Сравнение прогнозов для Dashboard с результатами ноутбуков."""

import unittest
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
from polars.testing import assert_frame_equal

from src.alerts import DATA_DIR, load_alerts, predict_alerts
from src.outage_prediction import OutagePredictor

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["station_id", "alert_time"]


class TestDashboardFiles(unittest.TestCase):
    def test_dashboard_inputs_match_ready_alerts(self):
        inputs_path = DATA_DIR / "outage_alert_inputs.parquet"
        alerts_path = DATA_DIR / "outage_alerts.parquet"
        if not inputs_path.is_file() or not alerts_path.is_file():
            self.skipTest("Для сравнения нужны оба файла Dashboard")

        inputs = pl.read_parquet(inputs_path)
        expected = load_alerts(alerts_path)
        self.assertNotIn("remaining_minutes", inputs.columns)
        self.assertNotIn("is_long_outage", inputs.columns)
        self.assertEqual(inputs.height, 631)
        self.assertEqual(expected["is_long_alert"].sum(), 131)
        assert_frame_equal(predict_alerts(inputs), expected, check_exact=True)

        priority = load_alerts(alerts_path, station_id=753, high_only=True)
        self.assertEqual(priority.height, 2)
        self.assertTrue(priority["is_long_alert"].all())


class TestOutageParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Все таблицы должны быть из одной выгрузки.
        files = ["outage_features.parquet", "outage_candidates.parquet", "outage_alerts.parquet"]
        for folder in [ROOT / "data" / "processed", ROOT, ROOT.parent]:
            directory = folder / "outages"
            if all((directory / name).is_file() for name in files):
                break
        else:
            raise unittest.SkipTest("Нет полной выгрузки признаков, сигналов и предупреждений")

        cls.features = pl.read_parquet(directory / "outage_features.parquet").filter(
            pl.col("split").is_in(["val", "test"])
        )
        cls.candidates = pl.read_parquet(directory / "outage_candidates.parquet")
        cls.expected = pl.read_parquet(directory / "outage_alerts.parquet")
        cls.predictions_path = directory / "outage_predictions.parquet"
        # Меняем порядок событий, чтобы выявить объединение по позиции строки.
        cls.features = cls.features.reverse()
        cls.actual = predict_alerts(cls.features, cls.candidates)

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
            self.skipTest("Нет прогнозов из outage_model.ipynb")
        columns = KEYS + ["split", "predicted_remaining_minutes"]
        expected = pl.read_parquet(self.predictions_path, columns=columns)
        actual = self.actual.select(columns)
        assert_frame_equal(actual.sort(KEYS), expected.sort(KEYS), check_exact=True)

    def test_classifier_threshold_in_saved_model(self):
        predictor = OutagePredictor()
        values = self.features.select(predictor.feature_columns).to_numpy()
        decisions = predictor.classifier.predict(values)
        np.testing.assert_array_equal(decisions, self.actual["is_long_alert"].to_numpy())
        boundary = self.actual.filter(pl.col("long_outage_probability") == predictor.threshold)
        self.assertEqual(boundary.height, 1)
        self.assertTrue(boundary["is_long_alert"].item())

    def test_single_event_station_753(self):
        # Приоритет проверки и возможное перераспределение нагрузки независимы.
        for moment, severity, shift in [
            (datetime(2014, 10, 24, 1), "high", False),
            (datetime(2014, 11, 15, 19), "normal", True),
        ]:
            with self.subTest(moment=moment):
                mask = (pl.col("station_id") == 753) & (pl.col("alert_time") == moment)
                features = self.features.filter(mask).drop("remaining_minutes")
                actual = predict_alerts(features, self.candidates.filter(mask))
                assert_frame_equal(actual, self.expected.filter(mask), check_exact=True)
                self.assertEqual(actual["severity"].item(), severity)
                self.assertEqual(actual["possible_shift"].item(), shift)
