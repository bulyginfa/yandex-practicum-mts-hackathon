"""Границы наблюдений и отсутствие сведений из будущего в открытых срезах."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
import polars as pl

from src.outage_history import GAPS_FILE, build_history
from src.outage_observations import (
    neighbor_evidence,
    observation_grid,
    prepare_observations,
)
from src.outage_paths import (
    DATA_DIR,
    MODEL_DIR,
    NOTEBOOK_DIR,
    OUTAGES_DIR,
    RAW_DIR,
    ROOT,
    TOWER_DIR,
)
from src.outage_sessions import read_sessions, session_files


class DetectorHistoryTest(unittest.TestCase):
    def test_only_completed_detector_gaps_are_excluded(self):
        with TemporaryDirectory() as folder:
            base = Path(folder)
            tower = base / "tower_load"
            tower.mkdir()
            source = base / "outages"
            source.mkdir()
            cutoff = pd.Timestamp("2014-07-02 12:00")
            dates = pd.date_range("2014-06-01", cutoff, freq="30min", inclusive="left")
            gap = cutoff - pd.Timedelta(hours=13)
            pd.DataFrame(
                {"station_id": [1, 2], "latitude": [31.0, 31.001], "longitude": 121.0}
            ).to_parquet(tower / "station_mapping.parquet")
            data = pd.MultiIndex.from_product(
                [[1, 2], dates], names=["station_id", "interval_start"]
            ).to_frame(index=False)
            data["session_count"] = np.where(data.interval_start == gap, 45, 1)
            data["avg_concurrent_users"] = 1.0
            data.to_parquet(tower / "train_load_30m.parquet")
            events = pd.DataFrame({"station_id": [1], "alert_time": [cutoff]})
            gaps_path = source / GAPS_FILE

            # Без полной проверки нельзя молча вернуться к одним только стартам.
            with self.assertRaisesRegex(FileNotFoundError, "outage_detection"):
                build_history(events, tower, splits=("train",), gaps_path=gaps_path)
            pd.DataFrame({"interval_start": [gap, cutoff]}).to_parquet(gaps_path)
            result = build_history(events, tower, splits=("train",), gaps_path=gaps_path)
            self.assertEqual(result.hist_starts_per_hour_before_gap.item(), 2.0)
            pd.DataFrame({"interval_start": [gap]}).to_parquet(gaps_path)
            pd.testing.assert_frame_equal(
                result, build_history(events, tower, splits=("train",), gaps_path=gaps_path)
            )


class InputPathsTest(unittest.TestCase):
    def test_fixed_directories(self):
        root = Path(__file__).resolve().parents[1]
        self.assertEqual(ROOT, root)
        self.assertEqual(TOWER_DIR, root / "tower_load")
        self.assertEqual(RAW_DIR, root / "data" / "raw" / "Shanghai-Telcome-Six-Months-DataSet")
        self.assertEqual(OUTAGES_DIR, root / "data" / "interim" / "outages")
        self.assertEqual(NOTEBOOK_DIR, OUTAGES_DIR / "notebooks")
        self.assertEqual(DATA_DIR, root / "data" / "processed")
        self.assertEqual(MODEL_DIR, root / "models" / "outage")

    def test_exact_session_filenames_and_cutoff(self):
        with TemporaryDirectory() as folder:
            raw = Path(folder)
            files = []
            for month, last_day in enumerate([30, 31, 31, 30, 31, 30], start=6):
                files.append(raw / f"data_{month}.1~{month}.15.xlsx")
                files.append(raw / f"data_{month}.16~{month}.{last_day}.xlsx")
            for path in files[:8]:
                path.touch()
            self.assertEqual(session_files(raw, pd.Timestamp("2014-10-01")), files[:8])

            for path in files[8:]:
                path.touch()
            # Похожее имя не должно мешать чтению или заменять отсутствующий файл.
            (raw / "data_11.16~copy.xlsx").touch()
            cutoff = pd.Timestamp("2014-12-01")
            self.assertEqual(session_files(raw, cutoff), files)
            files[-1].unlink()
            with self.assertRaises(FileNotFoundError) as error:
                session_files(raw, cutoff)
            self.assertIn(str(files[-1]), str(error.exception))


class StationMappingTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tower = Path(directory.name) / "tower_load"
        self.tower.mkdir()
        self.shared = self.tower.parent / "station_mapping.parquet"
        self.local = self.tower / "station_mapping.parquet"

    def test_mapping_outside_export_is_ignored(self):
        self.shared.touch()
        with self.assertRaises(FileNotFoundError) as error:
            read_sessions(self.tower, self.tower.parent, pd.Timestamp("2014-06-02"))
        self.assertIn(str(self.local.relative_to(self.tower.parent)), str(error.exception))

    def test_read_sessions_with_local_mapping(self):
        pl.DataFrame({"station_id": [7], "latitude": [31.0], "longitude": [121.0]}).write_parquet(
            self.local
        )
        session = pl.DataFrame(
            {
                "latitude": [31.0],
                "longitude": [121.0],
                "user id": [123],
                "start time": [pd.Timestamp("2014-06-01 10:00")],
                "end time": [pd.Timestamp("2014-06-01 10:20")],
            }
        )
        with (
            patch("src.outage_sessions.session_files", return_value=[Path("data_6.1~6.15.xlsx")]),
            patch("src.outage_sessions.pl.read_excel", return_value=session),
        ):
            result = read_sessions(self.tower, self.tower.parent, pd.Timestamp("2014-06-02"))
        self.assertEqual(result["station_id"].to_list(), [7])


class ObservationsTest(unittest.TestCase):
    def setUp(self):
        self.t = pd.Timestamp("2014-08-03 10:00")
        self.stop = self.t + pd.Timedelta("3h")
        self.starts = pd.DatetimeIndex([self.t - pd.Timedelta("3h"), self.t + pd.Timedelta("1h")])
        self.gaps = pd.DatetimeIndex([])

    def test_strict_boundary(self):
        times, status = observation_grid(self.t, self.stop, self.starts, self.gaps)
        self.assertEqual(status, ["open", "open", "open", "closed"])
        self.assertEqual(times[-1], self.t + pd.Timedelta("90min"))

    def test_end_and_gap(self):
        # Если в том же получасе есть старт и сетевой пропуск, результат ненадёжен.
        gaps = pd.DatetimeIndex([self.t + pd.Timedelta("1h")])
        _, status = observation_grid(self.t, self.stop, self.starts, gaps)
        self.assertEqual(status, ["open", "open", "open", "data_gap"])
        _, status = observation_grid(self.t, self.stop, self.starts[:1], self.gaps)
        self.assertEqual(status[-1], "censored")

    def test_observed_only(self):
        users = np.ones((3, 1500))
        users[:, 1398:1400] = 0.4
        starts = np.zeros_like(users)
        bad = np.zeros(1500, bool)
        positions = np.array([1399, 1400])
        before = neighbor_evidence(positions, starts, users, bad)
        self.assertEqual(before["below_50"].tolist(), [0, 3])
        users[:, 1400:] = 0
        pd.testing.assert_frame_equal(before, neighbor_evidence(positions, starts, users, bad))
        bad[1398] = True
        self.assertEqual(neighbor_evidence(positions, starts, users, bad)["below_50"].iloc[-1], 0)

    def test_session_age_and_recovery(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        tower = Path(directory.name) / "tower_load"
        tower.mkdir()
        ids = [1, 2]
        dates = pd.date_range("2014-06-01", self.stop, freq="30min", inclusive="left")
        pd.DataFrame(
            {"station_id": ids, "latitude": [31.0, 31.001], "longitude": 121.0}
        ).to_parquet(tower / "station_mapping.parquet")
        pd.DataFrame({"interval_start": dates[:0]}).to_parquet(tower / "network_event_gaps.parquet")
        data = pd.MultiIndex.from_product([ids, dates], names=["station_id", "interval_start"])
        data.to_frame(index=False).assign(session_count=1, avg_concurrent_users=1.0).to_parquet(
            tower / "train_load_30m.parquet"
        )

        events = pd.DataFrame({"station_id": ids, "alert_time": self.t}, index=[8, 3])
        # Окончание в момент сигнала ещё неизвестно. Для второй станции нет сессий.
        sessions = pl.DataFrame(
            {
                "station_id": [1, 1, 1],
                "is_start": [True, True, True],
                "start": [self.starts[0], self.starts[0], self.starts[1]],
                "end": [self.t - pd.Timedelta("132min30s"), self.t, None],
            }
        )
        with patch("src.outage_observations.read_sessions", return_value=sessions):
            ages, history = prepare_observations(events, tower, tower, cutoff=self.stop)
            # Перенос справочника из каталога выгрузки должен остановить расчёт.
            (tower / "station_mapping.parquet").rename(tower.parent / "station_mapping.parquet")
            with self.assertRaisesRegex(FileNotFoundError, "station_mapping"):
                prepare_observations(events, tower, tower, cutoff=self.stop)
        self.assertEqual(ages.name, "exact_age_minutes")
        self.assertEqual(ages.to_dict(), {8: 132.5, 3: -1.0})
        self.assertEqual(
            history.groupby("station_id").status.last().to_dict(), {1: "closed", 2: "censored"}
        )
        self.assertEqual(
            history.loc[history.station_id.eq(1), "as_of_time"].max(),
            self.t + pd.Timedelta("90min"),
        )
        self.assertFalse({"user id", "start", "end", "remaining_minutes"}.intersection(history))
