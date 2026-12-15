"""Проверки готовой выгрузки и пересчёта по входам без исходов."""

import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd
import polars as pl
from polars.testing import assert_frame_equal

from src.outage_bundle import (
    ALERTS,
    INPUTS,
    MANIFEST,
    OBSERVATIONS,
    UPDATES,
    load_updates,
    public_table,
    verify_predictions,
    _hash,
)
from src.outage_paths import ROOT
from src.outage_timeline import KEYS, MINUTES, RISK, VERSION, predict_history, update_event


class BundleTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.bundle = Path(temp.name)
        self.time = datetime(2014, 9, 8, 11, 30)
        frame = pl.DataFrame(
            {
                "station_id": [550, 550],
                "alert_time": [self.time] * 2,
                "as_of_time": [self.time, datetime(2014, 9, 8, 12)],
                "model_version": [VERSION] * 2,
                "status": ["open", "closed"],
                "is_high_priority": [False, False],
            }
        )
        from src.outage_bundle import FIELDS

        frame = frame.with_columns(
            *[pl.lit(None).alias(c) for c in FIELDS if c not in frame.columns]
        )
        (self.bundle / UPDATES).parent.mkdir(parents=True)
        frame.write_parquet(self.bundle / UPDATES)
        self.info = {
            "model_version": VERSION,
            "sha256": {UPDATES.as_posix(): _hash(self.bundle / UPDATES)},
        }
        (self.bundle / MANIFEST).write_text(json.dumps(self.info))

    def test_snapshot_at_time(self):
        rows = load_updates(self.bundle, 550, self.time)
        self.assertEqual(rows["status"].to_list(), ["open"])
        self.assertEqual(
            load_updates(self.bundle / UPDATES, None, datetime(2014, 9, 8, 12)).height, 2
        )
        self.assertTrue(load_updates(self.bundle, 999, self.time).is_empty())
        with self.assertRaisesRegex(ValueError, "data/processed"):
            load_updates(self.bundle / UPDATES.name, 550, self.time)

    def test_dashboard_allowlist(self):
        table = pl.DataFrame(
            {
                "station_id": [550],
                "remaining_minutes": [4],
                "future_value": [1],
                "user_id": [10],
                "known_at": [self.time],
                "next_session_start": [self.time],
            }
        )
        self.assertEqual(public_table(table).columns, ["station_id"])

    def test_same_version(self):
        path = self.bundle / MANIFEST
        path.write_text(json.dumps({**self.info, "model_version": "v2"}))
        with self.assertRaises(ValueError):
            load_updates(self.bundle, 550, self.time)
        path.write_text(json.dumps(self.info))
        (self.bundle / UPDATES).write_bytes(b"bad")
        with self.assertRaises(ValueError):
            load_updates(self.bundle, 550, self.time)


@unittest.skipUnless((ROOT / INPUTS).is_file(), "Нет локальной выгрузки Dashboard")
class CombinedHistoryTest(unittest.TestCase):
    def test_recalculate_all(self):
        self.assertEqual(verify_predictions(ROOT), 3106)
        for file in (INPUTS, OBSERVATIONS, ALERTS, UPDATES):
            self.assertFalse(
                {"user_id", "remaining_minutes", "known_at", "next_session_start"}.intersection(
                    pl.read_parquet_schema(ROOT / file)
                )
            )

    def test_v1_priority_on_every_slice(self):
        updates = pl.read_parquet(ROOT / UPDATES)
        alerts = pl.read_parquet(ROOT / ALERTS)
        self.assertEqual(updates["model_version"].unique().to_list(), [VERSION])
        first = updates.filter(pl.col("alert_time") == pl.col("as_of_time"))
        self.assertEqual(first.height, 631)
        assert_frame_equal(
            first.select(*KEYS, MINUTES, RISK).sort(KEYS),
            alerts.select(*KEYS, MINUTES, RISK).sort(KEYS),
            check_exact=True,
        )
        joined = updates.join(alerts.select(*KEYS, "is_long_alert"), on=KEYS, validate="m:1")
        self.assertEqual(joined.height, updates.height)
        self.assertTrue((joined["is_high_priority"] == joined["is_long_alert"]).all())
        self.assertTrue(
            joined.filter(pl.col("is_high_priority"))
            .select((pl.col("first_high_at") == pl.col("alert_time")).all())
            .item()
        )
        self.assertEqual(joined["is_new_escalation"].sum(), 125)
        self.assertFalse(
            joined.filter(pl.col("as_of_time") > pl.col("alert_time"))["is_new_escalation"].any()
        )

    def test_979_uses_v1_then_conditional_estimates(self):
        start = pd.Timestamp("2014-11-27 10:30")
        at = start + pd.Timedelta("240min")
        inputs = pd.read_parquet(ROOT / INPUTS)
        event = inputs.loc[(inputs.station_id == 979) & (inputs.alert_time == start)]
        observations = pd.read_parquet(ROOT / OBSERVATIONS)
        rows = predict_history(event, observations)
        self.assertAlmostEqual(rows.iloc[0][MINUTES], 33.507883, places=5)
        self.assertAlmostEqual(rows.iloc[0][RISK], 0.034216, places=5)
        self.assertAlmostEqual(rows.iloc[1][MINUTES], 32.890790, places=5)
        self.assertAlmostEqual(rows.iloc[1][RISK], 0.017131, places=5)
        self.assertFalse(rows.is_high_priority.any())
        # Даже если передать готовое решение или будущие исходы, они не заменят расчёт.
        signal = {**event.iloc[0], "is_high_priority": True, RISK: 1.0, "remaining_minutes": 400}
        full = update_event(signal, observations, at)
        prefix = update_event(signal, observations.loc[observations.as_of_time <= at], at)
        self.assertEqual(full, prefix)
        self.assertFalse(full["is_high_priority"])
        self.assertAlmostEqual(full[RISK], 0.824353, places=5)
        self.assertAlmostEqual(full[MINUTES], 44.318923, places=5)
        self.assertEqual(rows.iloc[-1].status, "closed")
        self.assertTrue(pd.isna(rows.iloc[-1][MINUTES]))
