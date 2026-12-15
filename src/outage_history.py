"""Признаки ожидания следующего подключения по завершённым получасам."""

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from .outage_paths import OUTAGES_DIR

DAY = 48
DAYS = 28
HORIZON = 24  # 12 часов в прошлые дни
GAPS_FILE = "outage_network_gaps.parquet"


def _neighbors(stations, requested):
    """Те же пять ближайших станций в радиусе 2 км, что в детекторе."""
    lat, lon = np.radians(stations[["latitude", "longitude"]].to_numpy().T)
    result = {}
    for station in requested:
        i = stations.index.get_loc(station)
        a = (
            np.sin((lat - lat[i]) / 2) ** 2
            + np.cos(lat[i]) * np.cos(lat) * np.sin((lon - lon[i]) / 2) ** 2
        )
        distance = 12742 * np.arcsin(np.sqrt(a.clip(0, 1)))
        distance[i] = np.inf
        nearest = np.argsort(distance, kind="stable")[:5]
        result[station] = stations.index[nearest[distance[nearest] <= 2]]
        if result[station].empty:
            raise ValueError(f"У станции {station} нет соседей в радиусе 2 км")
    return result


def _detector_mask(path, grid, cutoff):
    """К моменту расчёта доступны только уже завершившиеся получасы."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Нет {path}. Выполните outage_detection.ipynb с USE_SESSIONS = True."
        )
    gaps = pd.read_parquet(
        path, columns=["interval_start"], filters=[("interval_start", "<", cutoff)]
    )["interval_start"]
    if gaps.duplicated().any() or not gaps.isin(grid).all():
        raise ValueError("Проверьте сетку и уникальность пропусков детектора")
    return grid.isin(gaps)


def _read_load(tower_dir, ids, cutoff, splits, *, sessions=None, gaps_path=None):
    files = [tower_dir / f"{split}_load_30m.parquet" for split in splits]
    source = pl.scan_parquet(files).filter(pl.col("interval_start") < cutoff)
    network = (
        source.group_by("interval_start")
        .agg(pl.col("session_count").sum())
        .sort("interval_start")
        .collect(engine="streaming")
        .to_pandas()
        .set_index("interval_start")["session_count"]
    )
    grid = network.index
    if not grid.equals(
        pd.date_range(grid.min(), cutoff, freq="30min", inclusive="left", unit=grid.unit)
    ):
        raise ValueError("Нарушена сетка получасов")

    if gaps_path is not None:
        # В выгрузке детектора уже учтены пропуски по окончаниям сессий.
        bad = _detector_mask(gaps_path, grid, cutoff)
    elif sessions is not None:
        # При отдельном расчёте наблюдений без выгрузки используем исходные сессии.
        clock = grid.hour * 2 + grid.minute // 30
        bad = _detector_mask(tower_dir / "network_event_gaps.parquet", grid, cutoff)

        def low_activity(counts):
            usual = counts.groupby(clock).transform(lambda s: s.shift().rolling(DAYS).median())
            return (counts < 0.20 * usual).to_numpy()

        # При воспроизведении истории доступны и окончания, и старты без
        # координат. Старты известных станций уже посчитаны в агрегатах.
        def slot_counts(times):
            slots = grid.get_indexer(times.dt.truncate("30m").to_numpy())
            return np.bincount(slots[slots >= 0], minlength=len(grid))

        missing = sessions.filter(pl.col("station_id").is_null() & pl.col("is_start"))
        network = network + slot_counts(missing["start"])
        bad |= low_activity(pd.Series(slot_counts(sessions["end"]), index=grid))
        bad |= low_activity(network)
    else:
        raise ValueError("Нужны пропуски детектора или исходные сессии")

    # Храним только нужные станции и соседей. Порядок строк в Parquet не важен.
    starts = np.full((len(ids), len(grid)), np.nan, dtype=np.float32)
    users = np.full_like(starts, np.nan)
    data = source.filter(pl.col("station_id").is_in(ids.tolist())).select(
        "station_id", "interval_start", "session_count", "avg_concurrent_users"
    )
    count = 0
    for batch in data.collect_batches(chunk_size=200_000, engine="streaming"):
        row = ids.get_indexer(batch["station_id"].to_numpy())
        col = grid.get_indexer(batch["interval_start"].to_numpy())
        starts[row, col] = batch["session_count"].to_numpy()
        users[row, col] = batch["avg_concurrent_users"].to_numpy()
        count += len(batch)
    if count != starts.size or not np.isfinite(starts).all() or not np.isfinite(users).all():
        raise ValueError("Неполная история или повторные строки в агрегатах")
    return grid, bad, starts, users


def _profile(t, row, near, starts, users, bad, weekend):
    # Сравниваем с тем же временем 1–28 суток назад. Самое позднее окно
    # заканчивается за 12 часов до сигнала, даже если пересекает полночь.
    if t < DAYS * DAY + 4:
        raise ValueError("Нужно 28 дней истории до начала двухчасового перерыва")
    # Для сравнения нагрузки нужны также два часа перед началом перерыва.
    # В первый день расчёта самый дальний аналог может выйти за левую границу.
    days = np.arange(1, min(DAYS, (t - 8) // DAY) + 1)
    origin = t - DAY * days
    slots = origin[:, None] + np.arange(HORIZON)
    before = origin[:, None] + np.arange(-4, 0)
    valid = ~bad[slots].any(axis=1) & ~bad[before].any(axis=1) & ~bad[before - 4].any(axis=1)
    if not valid.any() or bad[t - 8 : t].any():
        raise ValueError("В доступной истории или перед сигналом есть сетевые пропуски")
    same = valid & (weekend[origin] == weekend[t])
    recent = valid & (days <= 7)
    # Если все такие дни отброшены, берём среднее по доступным дням.
    if not same.any():
        same = valid
    if not recent.any():
        recent = valid

    # session_count считает старты, включая короткие сессии. Активные
    # подключения, начавшиеся раньше, учитываются отдельно в нагрузке.
    daily = starts[row, slots]
    hour = daily[:, :2].sum(axis=1)
    four = daily[:, :8].sum(axis=1)
    found = daily > 0
    # Точного момента старта в агрегатах нет. Используем середину первого
    # непустого получаса, а при отсутствии стартов за 12 ч ограничиваем ожидание.
    wait = np.where(found.any(axis=1), found.argmax(axis=1) * 30 + 15, HORIZON * 30)
    past_users = users[row, before[same]].mean()
    now_users = users[row, t - 8 : t - 4].mean()
    previous = np.arange(t - DAY, t - 4)
    previous = previous[~bad[previous]]
    last_starts = previous[starts[row, previous] > 0]

    # Сравниваем соседей во время уже наблюдаемого перерыва со своим
    # историческим уровнем. Единица в отношении сглаживает низкие значения.
    during = np.arange(t - 4, t)
    old = before[same]
    near_starts = starts[near[:, None], during].sum(axis=1).mean()
    usual_starts = starts[near[:, None, None], old].sum(axis=2).mean()
    near_users = users[near[:, None], during].mean(axis=1)
    usual_users = users[near[:, None, None], old].mean(axis=(1, 2))
    return {
        "hist_mean_starts_1h": hour[valid].mean(),
        "hist_mean_starts_4h": four[valid].mean(),
        "hist_no_start_share_1h": (hour[valid] == 0).mean(),
        "hist_no_start_share_4h": (four[valid] == 0).mean(),
        "hist_same_type_no_start_share_4h": (four[same] == 0).mean(),
        "hist_recent_no_start_share_4h": (four[recent] == 0).mean(),
        "hist_mean_wait_min": wait[valid].mean(),
        "hist_median_wait_min": np.median(wait[valid]),
        "hist_p90_wait_min": np.quantile(wait[valid], 0.9),
        "hist_same_type_mean_wait_min": wait[same].mean(),
        "hist_recent_mean_wait_min": wait[recent].mean(),
        "hist_recent_start_ratio": (1 + four[recent].mean()) / (1 + four[valid].mean()),
        "hist_starts_per_hour_before_gap": 2 * starts[row, previous].mean(),
        "hist_last_start_age_min": (t - last_starts[-1]) * 30 if last_starts.size else DAY * 30,
        "hist_before_load_ratio": (1 + now_users) / (1 + users[row, old - 4].mean()),
        "hist_usual_load_4h": users[row, slots[valid, :8]].mean(),
        "neighbor_starts_per_station_2h": near_starts,
        "neighbor_start_ratio": (1 + near_starts) / (1 + usual_starts),
        "neighbor_load_ratio": (1 + near_users.mean()) / (1 + usual_users.mean()),
        "neighbor_peak_load_ratio": ((1 + near_users) / (1 + usual_users)).max(),
        "neighbor_usual_load_vs_station": (1 + usual_users.mean()) / (1 + past_users),
    }


def build_history(
    events: pd.DataFrame,
    tower_dir: Path,
    *,
    splits: tuple[str, ...] = ("train", "val", "test"),
    gaps_path: Path = OUTAGES_DIR / GAPS_FILE,
) -> pd.DataFrame:
    """Для каждого сигнала возвращает числовые признаки в исходном порядке."""
    times = pd.to_datetime(events["alert_time"])
    if times.isna().any() or not times.eq(times.dt.floor("30min")).all():
        raise ValueError("Время сигнала должно приходиться на границу получаса")
    stations = (
        pd.read_parquet(tower_dir / "station_mapping.parquet").set_index("station_id").sort_index()
    )
    groups = _neighbors(stations, events["station_id"].unique())
    ids = pd.Index(sorted(set(groups).union(*groups.values())))
    neighbors = {key: ids.get_indexer(values) for key, values in groups.items()}
    grid, bad, starts, users = _read_load(tower_dir, ids, times.max(), splits, gaps_path=gaps_path)
    # t соответствует началу первого ещё неизвестного получаса.
    positions = grid.searchsorted(times)
    weekend = grid.append(pd.DatetimeIndex([times.max()])).day_of_week.to_numpy() >= 5
    rows = [
        _profile(t, ids.get_loc(station), neighbors[station], starts, users, bad, weekend)
        for station, t in zip(events["station_id"], positions)
    ]
    return pd.DataFrame(rows, index=events.index, dtype=float)
