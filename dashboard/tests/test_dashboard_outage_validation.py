"""Параметры ссылки на страницу предупреждений."""

import unittest
from pathlib import Path

import polars as pl
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
PAGE = ROOT / "pages/4_outages.py"


class OutageLinkTests(unittest.TestCase):
    def open_page(self, station):
        app = AppTest.from_file(str(PAGE), default_timeout=60)
        app.query_params.update(station=station, at="2014-11-27T10:30")
        return app.run()

    def assert_default_example(self, app):
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual(len(app.warning), 1)
        self.assertIn("исходный срез", app.warning[0].value)
        self.assertEqual(app.query_params, {"station": "753", "at": "2014-10-24T01:00"})
        self.assertIn("Станция №753", app.markdown[-1].value)
        self.assertIn("Первый прогноз v1", app.markdown[-1].value)

    def test_invalid_station(self):
        for value in ("1" * 50, "3043", "0", "-1", "9_79", "abc", ""):
            with self.subTest(station=value):
                self.assert_default_example(self.open_page(value))

    def test_invalid_station_resets_existing_selection(self):
        app = self.open_page("979")
        app.selectbox(key="priority").select("Обычный").run()
        self.assertIn("Станция №979", app.markdown[-1].value)
        app.query_params["station"] = "1" * 50
        self.assert_default_example(app.run())
        self.assertEqual(app.selectbox(key="priority").value, "Все")

    def test_station_limits_without_signals(self):
        mapping = ROOT / "examples/station_mapping.parquet"
        ids = pl.read_parquet(mapping, columns=["station_id"])["station_id"]
        self.assertEqual(ids.sort().to_list(), list(range(1, 3043)))
        for station in (str(ids.min()), str(ids.max())):
            with self.subTest(station=station):
                app = self.open_page(station)
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                self.assertFalse(app.warning)
                self.assertEqual(app.query_params["station"], station)
                self.assertEqual(app.query_params["at"], "2014-11-27T10:30")
                self.assertIn("нет сигналов", app.info[0].value)
                self.assertFalse(app.get("plotly_chart"))
