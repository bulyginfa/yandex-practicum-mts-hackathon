"""Прямой запуск страницы с неполным июньским отчётом."""

import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from streamlit.testing.v1 import AppTest


class JuneReportTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.page = root / "anomaly_dashboard.py"
        shutil.copy(Path(__file__).resolve().parents[1] / self.page.name, self.page)
        self.report = root / "reports/anomalies/june_holdout_scores.parquet"
        self.report.parent.mkdir(parents=True)
        days = pd.date_range("2014-06-10", "2014-06-30")
        self.sessions = pd.DataFrame({
            "event_key": pd.array(range(len(days)), dtype="UInt64"),
            "start_time": days, "duration_known_at": days, "movement_known_at": days,
            "distance_km": 1.0, "gap_seconds": 1, "duration_seconds": 1, "switch_count": 1,
            "legacy_rule": True, "if_flag": False, "fast_move": False, "rare_route": False,
            "frequent_switch": False, "unusual_duration": False,
        })

    def check_rejection(self, rows, hint, period=0):
        rows.to_parquet(self.report, index=False)
        app = AppTest.from_file(str(self.page), default_timeout=30).run()
        if period:
            app.radio[0].set_value(app.radio[0].options[period]).run()
        self.assertFalse(app.exception)
        self.assertTrue(any(hint in msg.value for msg in [*app.error, *app.warning]))
        self.assertFalse(app.metric)
        self.assertFalse(app.dataframe)

    def test_missing_day(self):
        for day in (10, 12, 15, 16, 23, 30):
            with self.subTest(day=day):
                rows = self.sessions.loc[self.sessions.start_time.dt.day.ne(day)]
                self.check_rejection(rows, f"{day}.06", period=int(day >= 16))

    def test_too_few_sessions_despite_all_dates(self):
        for period in (0, 1):
            with self.subTest(period=period):
                self.check_rejection(self.sessions, "сессий, ожидалось", period)

    def test_repeated_period(self):
        first = self.sessions.loc[self.sessions.start_time.dt.day < 16]
        self.check_rejection(pd.concat([self.sessions, first]), "event_key")

    def test_same_key_in_different_periods(self):
        self.sessions.loc[20, "event_key"] = self.sessions.loc[0, "event_key"]
        self.check_rejection(self.sessions, "event_key")

    def test_missing_key(self):
        self.sessions.loc[0, "event_key"] = pd.NA
        self.check_rejection(self.sessions, "event_key")
