"""Проверки страницы прогноза нагрузки."""

import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from streamlit.testing.v1 import AppTest

from src.tower_load import TowerLoadPredictor

ROOT = Path(__file__).resolve().parents[1]


class TowerValidationTests(unittest.TestCase):
    def setUp(self):
        source = pd.read_parquet(ROOT / "examples/tower_load_demo.parquet")
        self.row = source.loc[source.interval_start == "2014-10-01 10:00"].copy()
        self.app = AppTest.from_file(str(ROOT / "pages/3_tower_load.py"), default_timeout=60).run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)

    def reject(self, frame, field):
        with patch.object(TowerLoadPredictor, "predict") as predict:
            self.app.file_uploader[0].upload("input.parquet", frame.to_parquet(index=False)).run()
            predict.assert_not_called()
        self.assertFalse(self.app.exception)
        self.assertIn(field, self.app.error[0].value)
        self.assertFalse(self.app.get("plotly_chart"))
        self.assertEqual(len(self.app.dataframe), 1)

    def test_missing_openmp_keeps_metrics(self):
        original_import = __import__

        def import_without_openmp(name, *args, **kwargs):
            if name == "lightgbm.basic":
                raise OSError("libomp.dylib")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", import_without_openmp):
            self.app.run()
        self.assertFalse(self.app.exception)
        self.assertIn("OpenMP", self.app.error[0].value)
        self.assertEqual(len(self.app.metric), 2)
        self.assertFalse(self.app.get("plotly_chart"))

    def test_station_and_coordinates(self):
        for station_id in (-1, 0, 3043):
            with self.subTest(station_id=station_id):
                self.reject(self.row.assign(station_id=station_id), "station_id")
        # У второй станции должны быть свои координаты, даже если выбрана первая.
        mixed = pd.concat([self.row, self.row.assign(station_id=1501)])
        self.reject(mixed, "latitude")
        self.reject(self.row.assign(longitude=0), "longitude")
        self.reject(self.row.assign(inside_region=0), "inside_region")

    def test_calendar(self):
        shifted = self.row.interval_start + pd.Timedelta(hours=6)
        self.reject(self.row.assign(interval_start=shifted), "hour")
        for name, value in [("half_hour_slot", 21), ("day_of_week", 2), ("is_weekend", 1),
                            ("hour", pd.NA), ("day_of_week", 3.5)]:
            with self.subTest(field=name, value=value):
                self.reject(self.row.assign(**{name: value}), name)
        self.reject(self.row.drop(columns="hour"), "hour")

    def test_weekend_and_monday(self):
        frames = [
            self.row.assign(interval_start=pd.Timestamp(start), day_of_week=day, is_weekend=weekend,
                            hour=hour, half_hour_slot=slot)
            for start, day, weekend, hour, slot in [
                ("2014-10-04 10:00", 6, 1, 10, 20),
                ("2014-10-05 23:30", 7, 1, 23, 47),
                ("2014-10-06 00:00", 1, 0, 0, 0),
            ]
        ]
        self.app.file_uploader[0].upload("week.parquet", pd.concat(frames).to_parquet(index=False)).run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.error)
        self.assertEqual(len(self.app.dataframe[1].value), 3)
