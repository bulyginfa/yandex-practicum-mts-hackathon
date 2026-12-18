"""Сессии до границы расчёта без выгрузки идентификаторов абонентов."""

from pathlib import Path

import pandas as pd
import polars as pl

from .outage_paths import SESSION_FILENAMES

TEST_START = pd.Timestamp("2014-10-01")


def session_files(raw: Path, cutoff: pd.Timestamp) -> list[Path]:
    """В сентябрьских XLSX есть августовские сессии. Отбираем по времени внутри файлов."""
    # До открытия теста используем только восемь файлов за июнь — сентябрь.
    names = SESSION_FILENAMES[:8] if cutoff <= TEST_START else SESSION_FILENAMES
    paths = [raw / name for name in names]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Нет файла сессий {path}")
    return paths


def read_sessions(tower: Path, raw: Path, cutoff: pd.Timestamp) -> pl.DataFrame:
    """Сохраняем строки без координат для проверки регистрации событий по всей сети."""
    coords = ["latitude", "longitude"]
    mapping = pl.read_parquet(tower / "station_mapping.parquet", columns=["station_id", *coords])
    parts = []
    for path in session_files(raw, cutoff):
        # Идентификатор нужен только для исключения повторов в пределах исходного файла.
        sessions = pl.read_excel(
            path,
            columns=[*coords, "user id", "start time", "end time"],
            engine="calamine",
            infer_schema_length=None,
        )
        # При открытии теста новые выгрузки не могут задним числом менять историю разработки.
        if path.name.startswith(("data_10.", "data_11.")):
            sessions = sessions.filter(pl.col("start time") >= TEST_START)
        parts.append(
            sessions.filter(pl.col("start time") < cutoff)
            .unique()
            # Два возможных окончания одной сессии не создают второй старт в прошлом.
            .with_columns(
                pl.struct([*coords, "user id", "start time"]).is_first_distinct().alias("is_start")
            )
            .join(mapping, on=coords, how="left", validate="m:1")
            .select(
                "station_id",
                "is_start",
                pl.col("start time").cast(pl.Datetime("us")).alias("start"),
                pl.when(pl.col("end time") < cutoff)
                .then(pl.col("end time"))
                .cast(pl.Datetime("us"))
                .alias("end"),
            )
        )
    return pl.concat(parts).sort(["station_id", "start", "end"])
