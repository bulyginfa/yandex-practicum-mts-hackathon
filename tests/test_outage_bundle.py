"""Проверки готовой выгрузки и пересчёта по входам без исходов."""

import json
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import pandas as pd
import polars as pl
from polars.testing import assert_frame_equal

from src.outage_bundle import (
    ALERTS,
    BUNDLE_FILES,
    deliver_reports,
    write_manifest,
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


class DeliveryTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.destination = self.root / "dashboard"
        self.destination.mkdir()
        for file in BUNDLE_FILES:
            (self.root / file).parent.mkdir(parents=True, exist_ok=True)
            (self.root / file).write_bytes(file.name.encode())
        write_manifest(self.root, 631, 3106)
        manifest = json.loads((self.root / MANIFEST).read_text())
        manifest["sha256"] = {
            file.name: manifest["sha256"][file.as_posix()] for file in (ALERTS, UPDATES)
        }
        (self.destination / MANIFEST.name).write_text(json.dumps(manifest))

    def test_bundle_includes_project_requirements(self):
        from src.train_outage import package_dashboard

        archive = self.root / "outage_bundle.zip"
        with patch("src.train_outage.verify_predictions"):
            package_dashboard(self.root, archive)
        with ZipFile(archive) as bundle:
            self.assertEqual(bundle.read("requirements.txt"), (ROOT / "requirements.txt").read_bytes())

    def test_delivery_matches_both_manifests_and_is_repeatable(self):
        manifests = [self.root / MANIFEST, self.destination / MANIFEST.name]
        old = [file.read_bytes() for file in manifests]
        deliver_reports(self.root, self.destination)
        target = self.destination / UPDATES.name
        stamp = target.stat().st_mtime_ns
        deliver_reports(self.root, self.destination)
        self.assertEqual(stamp, target.stat().st_mtime_ns)
        self.assertEqual(old, [file.read_bytes() for file in manifests])
        for file in (ALERTS, UPDATES):
            self.assertEqual(_hash(self.root / file), _hash(self.destination / file.name))

    def test_changed_source_stops_before_delivery(self):
        (self.root / UPDATES).write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, UPDATES.name):
            deliver_reports(self.root, self.destination)
        self.assertFalse((self.destination / ALERTS.name).exists())

    def test_changed_destination_stops_before_delivery(self):
        (self.destination / UPDATES.name).write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, UPDATES.name):
            deliver_reports(self.root, self.destination)
        self.assertFalse((self.destination / ALERTS.name).exists())

    def test_manifest_disagreement_stops_before_delivery(self):
        target = self.destination / MANIFEST.name
        manifest = json.loads(target.read_text())
        manifest["sha256"][UPDATES.name] = "0" * 64
        target.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, UPDATES.name):
            deliver_reports(self.root, self.destination)
        self.assertFalse((self.destination / ALERTS.name).exists())


@unittest.skipUnless((ROOT / INPUTS).is_file(), "Нет локальной выгрузки Dashboard")
class CombinedHistoryTest(unittest.TestCase):
    def test_independent_snapshot_excludes_september_events(self):
        october = datetime(2014, 10, 1)
        for at in (october, datetime(2014, 10, 24, 1), datetime(2014, 12, 1)):
            with self.subTest(at=at):
                rows = load_updates(ROOT, None, at, independent=True)
                full = load_updates(ROOT, None, at)
                self.assertGreater(full.height, rows.height)
                assert_frame_equal(rows, full.filter(pl.col("alert_time") >= october))
                self.assertTrue((rows["as_of_time"] <= at).all())
        first = rows.filter(pl.col("as_of_time") == pl.col("alert_time"))
        self.assertEqual((first.height, first["is_high_priority"].sum()), (400, 81))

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


class ManifestSchemaTest(unittest.TestCase):
    def test_exact_internal_paths(self):
        from src.outage_bundle import verify_bundle
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in BUNDLE_FILES:
                (root / name).parent.mkdir(exist_ok=True, parents=True)
                (root / name).write_bytes(b"test")
            write_manifest(root, 1, 2)
            info = json.loads((root / MANIFEST).read_text())
            info["sha256"][ALERTS.name] = _hash(root / ALERTS)
            (root / MANIFEST).write_text(json.dumps(info))
            with self.assertRaises(ValueError):
                verify_bundle(root)
