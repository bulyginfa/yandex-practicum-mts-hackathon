"""Приёмка на одних событиях, с повторной выборкой целых групп."""

import unittest
from datetime import datetime

import numpy as np
import polars as pl

from scripts.compare_candidates import decide, interval, pair_predictions
from scripts.validation_windows import load_protocol

PROTOCOL = load_protocol()


def sample(length=20):
    return pl.DataFrame({
        "event_key": [str(i) for i in range(length)],
        "group_id": [i % 7 for i in range(length)],
        "start": [datetime(2014, 9, 18)] * length,
        "known_at": [datetime(2014, 9, 19)] * length,
        "actual": [100.] * length,
        "slice": [i < 10 for i in range(length)],
        "saved": [80.] * length, "refit": [90.] * length, "candidate": [100.] * length,
    })


class ComparisonTest(unittest.TestCase):
    def test_pairing(self):
        rows = sample()
        base = rows.drop("saved", "refit", "candidate")
        pred = base.with_columns(pl.lit(80.).alias("saved"))
        self.assertTrue(pair_predictions(base, pred.reverse()).equals(rows.drop("refit", "candidate")))
        for broken in (pred.head(19), pl.concat([pred, pred.head(1)]),
                       pred.with_columns(pl.lit("x").alias("event_key")),
                       pred.with_columns(pl.col("actual") + 1),
                       pred.with_columns(pl.col("group_id") + 1),
                       pred.with_columns(pl.col("start") + pl.duration(hours=1))):
            with self.assertRaises(ValueError):
                pair_predictions(base, broken)
        with self.assertRaises(ValueError):
            decide("duration", rows.with_columns(pl.lit(datetime(2014, 10, 1)).alias("known_at")), PROTOCOL)

    def test_decision(self):
        rows = sample()
        verdict = decide("duration", rows, PROTOCOL)
        self.assertTrue(verdict["accepted"])
        self.assertEqual(verdict["interval"], [10., 10.])
        for bad in (rows.with_columns(pl.col("refit").alias("candidate")),
                    rows.with_columns(pl.lit(100.).alias("saved"), pl.lit(99.).alias("candidate")),
                    rows.with_columns(pl.Series("candidate", [150.] + [100.] * 19))):
            self.assertFalse(decide("duration", bad, PROTOCOL)["accepted"])

    def test_small_sample(self):
        rows = sample()
        self.assertTrue(decide("outage_time", rows, PROTOCOL)["accepted"])
        for bad in (rows.slice(1), rows.with_columns(pl.col("group_id") % 6), rows.head(10)):
            self.assertFalse(decide("outage_time", bad, PROTOCOL)["accepted"])
        gains = np.ones(2000)
        gains[:100] = np.nan
        self.assertEqual(interval(gains, PROTOCOL["bootstrap"]), [1., 1.])
        gains[100] = np.nan
        self.assertIsNone(interval(gains, PROTOCOL["bootstrap"]))

    def test_one_station_drives_gain(self):
        rows = sample().with_columns(
            pl.when(pl.col("group_id") == 0).then(100.).otherwise(90.).alias("candidate")
        )
        decision = decide("outage_time", rows, PROTOCOL)
        self.assertFalse(decision["accepted"])
        self.assertEqual(decision["leave_one_out"]["0"], 0.)

    def test_priority_and_station(self):
        rows = sample().with_columns(pl.col("slice").cast(pl.Int8).alias("actual"))
        for name in ("saved", "refit", "candidate"):
            rows = rows.with_columns(
                (pl.col("actual") * (0.5 if name == "candidate" else 0.4)).alias(name),
                pl.lit(0.5).alias(name + "_threshold"),
            )
        decision = decide("outage_priority", rows, PROTOCOL)
        self.assertTrue(decision["accepted"])
        self.assertEqual(decision["metrics"]["candidate"]["tp"], 10)
        ranking = sample().with_columns(
            pl.lit(3).alias("actual"), pl.lit([2, 3]).alias("saved"),
            pl.lit([2]).alias("refit"), pl.lit([3, 2]).alias("candidate"),
        )
        self.assertTrue(decide("station", ranking, PROTOCOL)["accepted"])
