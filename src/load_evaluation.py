"""Независимая сверка получасовых лагов с фактической нагрузкой станции."""

from datetime import timedelta
from pathlib import Path

import polars as pl

KEY = ["station_id", "interval_start"]
TARGET = "avg_concurrent_users"


def expected_lags(history: pl.DataFrame) -> pl.DataFrame:
    """Сначала проверить непрерывность времени, затем сдвинуть наблюдения."""
    data = history.select(*KEY, TARGET).sort(KEY)
    if data.is_empty() or any(data.null_count().row(0)) or not data[TARGET].is_finite().all():
        raise ValueError("Нет истории или пропущены значения")
    step = pl.col("interval_start").diff().over("station_id")
    if data.select((step != pl.duration(minutes=30)).any()).item():
        raise ValueError("Дубль или разрыв получасовой сетки")
    return data.select(
        *KEY, *[pl.col(TARGET).shift(n).over("station_id").alias(f"lag_{n}") for n in (1, 48)]
    )


def validate_lags(history: pl.DataFrame, features: pl.DataFrame) -> None:
    """Проверить все ключи среза и значения с точностью типа входа модели."""
    expected = expected_lags(history).filter(
        pl.col("interval_start").is_between(features["interval_start"].min(),
                                           features["interval_start"].max())
    )
    columns = KEY + ["lag_1", "lag_48"]
    actual = features.select(columns).sort(KEY)
    if (actual.is_empty() or any(expected.null_count().row(0))
            or not expected.cast(actual.schema).equals(actual)):
        raise ValueError("По станции и времени не совпали лаги или состав событий")


def validate_batch(folder: Path, batch: pl.DataFrame) -> None:
    """Подключить предыдущие сутки без загрузки всей сетки в память."""
    stations = batch["station_id"].unique()
    first = batch["interval_start"].min() - timedelta(days=1)
    last = batch["interval_start"].max()
    history = pl.concat([
        pl.scan_parquet(folder / f"{name}_load_30m.parquet")
        .filter(pl.col("station_id").is_in(stations.implode()),
                pl.col("interval_start").is_between(first, last))
        .select(*KEY, TARGET)
        for name in ("val", "test")
    ]).collect()
    validate_lags(history, batch)
