"""Идентичность сессий и точек подключения для сверки прогнозов."""

from hashlib import sha256
from pathlib import Path

import polars as pl

MAPPING_SHA256 = "a9d14846c872a626e3c186c8518d882e5d69cdb436aaa1f7a7f6cd03dfa57a72"
COORDINATES = ["latitude", "longitude"]
KEY_FIELDS = {
    "duration": ["month", "date", "user_id", "start_time", "end_time", *COORDINATES],
    "station": ["user_id", "start_time"],
}


def _validate_mapping(mapping: pl.DataFrame) -> None:
    points = mapping.select("station_id", *COORDINATES)
    if (any(points.null_count().row(0))
            or points["station_id"].n_unique() != points.height
            or points.n_unique(COORDINATES) != points.height):
        raise ValueError("Справочник должен однозначно связывать координаты и ID")


def read_mapping(path: Path) -> pl.DataFrame:
    """Прочитать ровно ту версию справочника, на которой обучены модели."""
    data = path.read_bytes()
    if sha256(data).hexdigest() != MAPPING_SHA256:
        raise ValueError(f"{path}: неверная SHA-256 справочника")
    mapping = pl.read_parquet(data)
    if mapping.height != 3042:
        raise ValueError("Изменилось число станций")
    _validate_mapping(mapping)
    return mapping


def attach_station_ids(sessions: pl.DataFrame, mapping: pl.DataFrame) -> pl.DataFrame:
    """Оставить неизвестные координаты без ID, сохранив порядок сессий."""
    _validate_mapping(mapping)
    return sessions.join(
        mapping.select(*COORDINATES, "station_id"),
        on=COORDINATES, how="left", validate="m:1", maintain_order="left",
    )


def add_event_key(frame: pl.DataFrame, task: str) -> pl.DataFrame:
    """Хешировать поля №02 или агрегированного старта до проекции признаков."""
    if task not in KEY_FIELDS:
        raise ValueError(f"Неизвестная задача {task}")
    # Порядок полей фиксирован. Время в микросекундах, пропуски в JSON явные.
    fields = [
        pl.col(name).dt.epoch("us") if name.endswith("_time") else pl.col(name)
        for name in KEY_FIELDS[task]
    ]
    encoded = pl.struct(fields).struct.json_encode()
    keys = []
    # Не держим в памяти текстовое представление всех 7 млн сессий.
    for batch in frame.select(KEY_FIELDS[task]).iter_slices(100_000):
        rows = batch.select(encoded).to_series()
        keys.append(pl.Series("event_key", [sha256(row.encode()).hexdigest() for row in rows]))
    key = pl.concat(keys) if keys else pl.Series("event_key", [], dtype=pl.String)
    if key.n_unique() != frame.height:
        raise ValueError(f"{task}: повтор ключа события")
    return frame.with_columns(key)
