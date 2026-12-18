"""Последовательность сессий без разрывов на границах файлов."""

from pathlib import Path

import numpy as np
import pandas as pd

FILES = ("data_6.1~6.15.parquet", "data_6.16~6.30.parquet", "data_7.1~7.15.parquet")
FIELDS = ["user_id", "start_time", "end_time", "latitude", "longitude"]
CUTOFF, MIDDLE, END = map(pd.Timestamp, ["2014-06-10", "2014-06-16", "2014-07-01"])
PERIODS = ((CUTOFF, MIDDLE), (MIDDLE, END))


def normalize(frame: pd.DataFrame) -> pd.DataFrame:
    """Совпавшие границы файлов не должны создавать дополнительные сессии."""
    names = {"user id": "user_id", "start time": "start_time", "end time": "end_time"}
    rows = frame.rename(columns=names)[FIELDS].drop_duplicates().dropna(
        subset=["user_id", "start_time"]
    ).sort_values(FIELDS, kind="stable", ignore_index=True)
    rows["event_key"] = pd.util.hash_pandas_object(rows, index=False)
    if not rows.event_key.is_unique:
        raise ValueError("Повтор ключа сессии")
    return rows


def load_june(folder: Path) -> pd.DataFrame:
    """Сохранить контекст до июня и старты 30 июня из июльского файла."""
    rows = normalize(pd.concat([pd.read_parquet(folder / f) for f in FILES], ignore_index=True))
    return rows.loc[rows.start_time < END].copy()


def build_pairs(frame: pd.DataFrame) -> pd.DataFrame:
    """Сохранить причины исключения, не соединяя сессии через пропуски."""
    rows = normalize(frame)
    rows["tied_start"] = rows.duplicated(["user_id", "start_time"], keep=False)
    # При обычном shift пропуск в первой строке преобразует uint64 в float.
    rows["event_key"] = rows.event_key.astype("UInt64")
    prev = rows.groupby("user_id", sort=False).shift()
    pairs = rows.join(prev.add_prefix("previous_"))
    pairs = pairs.loc[pairs.previous_start_time.notna()].copy()
    gap = (pairs.start_time - pairs.previous_end_time).dt.total_seconds()
    pairs["gap_seconds"] = gap
    valid = pd.Series(True, index=pairs.index)
    for prefix in ("", "previous_"):
        valid &= pairs[prefix + "latitude"].between(30.5, 31.9)
        valid &= pairs[prefix + "longitude"].between(120.8, 122.2)
    pairs["invalid_coordinates"] = ~valid
    pairs["ambiguous"] = pairs.tied_start | pairs.previous_tied_start.eq(True)
    pairs["overlap"] = gap.lt(0)
    pairs["invalid_time"] = ~(pairs.end_time.ge(pairs.start_time)
                              & pairs.previous_end_time.ge(pairs.previous_start_time))
    lat = np.radians(pairs.latitude)
    prev_lat = np.radians(pairs.previous_latitude)
    delta_lon = np.radians(pairs.longitude - pairs.previous_longitude)
    a = np.sin((lat - prev_lat) / 2)**2 + np.cos(lat) * np.cos(prev_lat) * np.sin(delta_lon / 2)**2
    pairs["distance_km"] = (12742 * np.arcsin(np.sqrt(a.clip(0, 1)))).where(valid)
    # При подключении окончание текущей сессии ещё не обязательно известно.
    usable = (gap.gt(0) & ~pairs.ambiguous
              & (pairs.end_time.isna() | pairs.end_time.ge(pairs.start_time))
              & pairs.previous_end_time.ge(pairs.previous_start_time))
    pairs["apparent_kmh"] = pairs.distance_km * 3600 / gap.where(usable)
    return pairs
