"""Проверки на настоящих преобразованиях №04 и поставленных моделях."""

import io
import unittest
from contextlib import redirect_stdout
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat
import numpy as np
import pandas as pd
import polars as pl

from src.event_keys import add_event_key, attach_station_ids, read_mapping
from src.user_behavior_predictor import UserBehaviorPredictor

ROOT = Path(__file__).resolve().parents[1]
MAPPING = ROOT.parent / "tower_load/station_mapping.parquet"


def sessions() -> pl.DataFrame:
    """Повторение, переход и завтрашняя точка с наименьшей широтой."""
    locations = pl.read_parquet(MAPPING).head(2)
    result = []
    for i, index in enumerate([0, 0, 1, 0, 1, 0, None]):
        lat, lon = (1.0, 1.0) if index is None else (
            locations[index, "latitude"], locations[index, "longitude"]
        )
        start = datetime(2014, 6, 1) + timedelta(hours=i)
        result.append(dict(user_id="example", start_time=start, month=6, date=1,
                           end_time=start + timedelta(minutes=5), latitude=lat,
                           longitude=lon, duration_sec=300, has_coordinates=True))
    return pl.DataFrame(result)


def notebook_features(frame: pl.DataFrame) -> pl.DataFrame:
    """Исполнить ячейки формирования признаков без записи полных таблиц."""
    book = nbformat.read(ROOT / "notebooks/04_user_behavior_preprocessing.ipynb", as_version=4)
    scope = dict(ROOT=ROOT, sessions=frame.lazy(), np=np, pd=pd, pl=pl,
                 display=lambda *_: None)
    selected = False
    with redirect_stdout(io.StringIO()):
        for cell in book.cells:
            if cell.id == "2b05c87e":
                selected = True
            if (selected or cell.id in {"fdb17308", "6ac02a55"}) and cell.cell_type == "code":
                exec(compile(cell.source, cell.id, "exec"), scope)
            if cell.id == "758fb54a":
                break
    return scope["duration_dataset"].collect().sort("start_time")


class EventKeysTest(unittest.TestCase):
    def test_future_station(self):
        data = sessions()
        cutoff = data[-1, "start_time"]
        model = UserBehaviorPredictor()
        self.assertEqual(len(model.feature_columns), 50)
        self.assertFalse(set(model.feature_columns) & {
            "event_key", "duration_sec", "end_time", "next_station_id", "next_start_time"
        })
        before = notebook_features(data.head(6))
        after = notebook_features(data)
        self.assertIsNone(after[-1, "station_id"])
        earlier = after.filter(pl.col("start_time") < cutoff)
        self.assertEqual(before.height, 6)
        self.assertTrue(before.equals(earlier))
        self.assertTrue(model.predict(before).equals(model.predict(earlier)))

        # Одновременный старт позже среза тоже не меняет историю.
        extra = data.tail(1).with_columns(pl.lit(None, dtype=pl.Float64).alias("latitude"))
        tied = notebook_features(pl.concat([extra, data]))
        self.assertTrue(before.equals(tied.filter(pl.col("start_time") < cutoff)))

    def test_simultaneous_sessions(self):
        frame = sessions().head(2).with_columns(
            pl.col("start_time").first(), pl.lit(None, dtype=pl.Float64).alias("latitude")
        )
        duration = add_event_key(frame, "duration")
        self.assertEqual(duration["event_key"].n_unique(), 2)
        self.assertTrue(duration.equals(add_event_key(frame.reverse(), "duration").reverse()))
        event = frame.unique(["user_id", "start_time"])
        self.assertEqual(add_event_key(event, "station").height, 1)
        with self.assertRaises(ValueError):
            add_event_key(frame, "station")
        with self.assertRaises(ValueError):
            add_event_key(pl.concat([frame, frame]), "duration")

    def test_mapping_is_versioned(self):
        mapping = read_mapping(MAPPING)
        with TemporaryDirectory() as folder:
            copy = Path(folder) / MAPPING.name
            mapping.reverse().write_parquet(copy)
            with self.assertRaises(ValueError):
                read_mapping(copy)
        for column in ["station_id", "latitude"]:
            broken = mapping.head(2)
            broken[1, column] = broken[0, column]
            if column == "latitude":
                broken[1, "longitude"] = broken[0, "longitude"]
            with self.assertRaises(ValueError):
                attach_station_ids(sessions(), broken)

    def test_conflicting_stations(self):
        # Один абонент отметился на двух известных станциях в одну секунду.
        frame = sessions().head(6)
        other = frame.slice(2, 1).with_columns(
            pl.lit(frame[0, "start_time"]).alias("start_time"),
            pl.lit(frame[0, "end_time"]).alias("end_time"),
        )
        events = pl.concat([frame, other])
        original = notebook_features(events).sort("event_key")
        reversed_rows = notebook_features(events.reverse()).sort("event_key")
        self.assertTrue(original.equals(reversed_rows))
        self.assertEqual(original.filter(pl.col("start_time") == frame[0, "start_time"])["station_id"].n_unique(), 2)
        model = UserBehaviorPredictor()
        self.assertTrue(model.predict(original).equals(model.predict(reversed_rows)))
