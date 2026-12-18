"""Календарные границы не совпадают с границами исходных файлов."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.fit_anomalies import training_pairs
from src.transitions import build_pairs, load_june


def session(start, latitude=31.0):
    time = pd.Timestamp(start)
    return {"start time": time, "end time": time + pd.Timedelta(minutes=1),
            "user id": "u", "latitude": latitude, "longitude": 121.0}


class CalendarTest(unittest.TestCase):
    def test_calendar_edges(self):
        first = session("2014-06-15 20:00")
        parts = {
            "6.1~6.15": [first],
            "6.16~6.30": [first, session("2014-06-15 23:00", 31.3)],
            "7.1~7.15": [session("2014-06-30 19:00"), session("2014-07-01")],
        }
        with TemporaryDirectory() as folder:
            for name, rows in parts.items():
                pd.DataFrame(rows).to_parquet(Path(folder) / f"data_{name}.parquet")
            rows = load_june(Path(folder))
            self.assertEqual(len(rows), 3)
            pairs = build_pairs(rows)
            self.assertEqual(len(pairs), 2)
            self.assertTrue(pairs.apparent_kmh.notna().all())
            self.assertEqual(list(pairs.start_time.dt.day), [15, 30])
            self.assertEqual(list(pairs.previous_start_time.dt.hour), [20, 23])
        with self.assertRaises(FileNotFoundError):
            load_june(Path(folder))

    def test_fixed_cutoff(self):
        rows = [session(f"2014-06-{i:02}", 31 + 0.01 * i) for i in range(1, 21)]
        rows[8]["end time"] = pd.Timestamp("2014-06-10")
        train = training_pairs(build_pairs(pd.DataFrame(rows)))
        self.assertEqual(len(train), 7)
        self.assertLess(train.start_time.max(), pd.Timestamp("2014-06-10"))
        self.assertLess(train.end_time.max(), pd.Timestamp("2014-06-10"))

    def test_invalid_pairs(self):
        rows = [session("2014-05-31 23:00"), session("2014-06-01", 31.2),
                session("2014-06-01", 31.4), session("2014-06-01 01:00"),
                session("2014-06-01 01:00:10"), session("2014-06-01 02:00", 99)]
        pairs = build_pairs(pd.DataFrame(rows))
        self.assertTrue(pairs.apparent_kmh.isna().all())
        self.assertEqual(pairs.ambiguous.sum(), 3)
        self.assertEqual(pairs.overlap.sum(), 2)
        self.assertEqual(pairs.invalid_coordinates.sum(), 1)
