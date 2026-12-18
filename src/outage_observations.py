"""Получасовые наблюдения до первого подключения или прекращения регистрации."""

from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

from .outage_history import DAY, DAYS, _neighbors, _read_load
from .outage_sessions import TEST_START, read_sessions
from .outage_timeline import EVIDENCE, KEYS, UPDATE_KEYS


def observation_grid(alert, cutoff, starts, gaps):
    """Начало сессии учитывается в первом срезе строго после него."""
    times = pd.date_range(alert, cutoff, freq="30min")
    if times.empty:
        raise ValueError("Сигнал за пределами периода наблюдения")
    end, status = len(times) - 1, "censored"
    # Если в получасе восстановления пропала регистрация, закрытие ненадёжно.
    for series, state in ((starts, "closed"), (gaps, "data_gap")):
        i = series.searchsorted(alert)
        if i < len(series):
            pos = times.searchsorted(series[i], side="right")
            if pos <= end:
                end, status = pos, state
    return times[: end + 1], ["open"] * end + [status]


def neighbor_evidence(positions, starts, users, bad):
    """Сравниваем два завершённых получаса с тем же временем за 28 прошлых дней."""
    recent = positions[:, None] - np.array([2, 1])
    history = recent[:, :, None] - DAY * np.arange(1, DAYS + 1)
    if history.min() < 0:
        raise ValueError("Недостаточно истории для сравнения нагрузки")
    available = ~bad[history]
    total = np.where(available, users[:, history], 0).sum(axis=-1, dtype=float)
    count = available.sum(axis=-1)
    usual = np.divide(total, count, out=np.zeros_like(total), where=count > 0)
    current = users[:, recent]
    valid = (usual > 0) & ~bad[recent]
    recorded = (starts[:, recent] > 0) | (current > 0)
    evidence = {
        "active_neighbors_1h": (recorded & ~bad[recent]).any(axis=2).sum(axis=0),
        "neighbor_starts_1h": starts[:, recent].sum(axis=(0, 2)),
        "neighbor_mean_load_1h": current.mean(axis=(0, 2)),
        "neighbor_normal_load_1h": usual.mean(axis=(0, 2)),
        "comparable_neighbors": valid.all(axis=2).sum(axis=0),
    }
    for percent in (30, 50, 70):
        reduced = valid & (current < (percent / 100) * usual)
        evidence[f"below_{percent}"] = reduced.all(axis=2).sum(axis=0)
    return pd.DataFrame(evidence)


def prepare_observations(
    events: pd.DataFrame,
    tower: Path,
    raw: Path,
    *,
    cutoff: pd.Timestamp = pd.Timestamp("2014-12-01"),
    gaps_path: Path | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """Для каждого сигнала возвращает возраст перерыва и доступные по шагам факты."""
    times = events.alert_time
    if (
        events.empty
        or events[KEYS].isna().any().any()
        or events.duplicated(KEYS).any()
        or not times.eq(times.dt.floor("30min")).all()
        or times.max() >= cutoff
        or cutoff != cutoff.floor("30min")
    ):
        raise ValueError("Нужны уникальные сигналы на границах получасов до конца наблюдений")
    stations = (
        pd.read_parquet(tower / "station_mapping.parquet").set_index("station_id").sort_index()
    )
    groups = _neighbors(stations, events.station_id.unique())
    ids = pd.Index(sorted(set().union(*groups.values())))
    splits = ["train"]
    if cutoff > pd.Timestamp("2014-09-01"):
        splits.append("val")
    if cutoff > TEST_START:
        splits.append("test")
    sessions = read_sessions(tower, raw, cutoff)
    grid, bad, starts, users = _read_load(
        tower, ids, cutoff, splits, sessions=sessions, gaps_path=gaps_path
    )
    gaps = grid[bad]

    # Из XLSX нужны точные границы сессий. В выдаче нет идентификаторов
    # абонентов, времени будущего подключения и итоговой длительности.
    local = sessions.filter(pl.col("station_id").is_in(list(map(int, groups))))
    observed = {
        station: (
            pd.DatetimeIndex(rows["start"].to_numpy()).sort_values(),
            pd.DatetimeIndex(rows["end"].drop_nulls().to_numpy()).sort_values(),
        )
        for (station,), rows in local.group_by("station_id")
    }
    empty = pd.DatetimeIndex([])
    ages, blocks = [], []
    for station, alert in events[KEYS].itertuples(index=False):
        connections, ends = observed.get(station, (empty, empty))
        # При отсутствии известного окончания используем начало пустого получаса.
        i = ends.searchsorted(alert)
        ages.append((alert - ends[i - 1]).total_seconds() / 60 if i else -1.0)
        times, states = observation_grid(alert, cutoff, connections, gaps)
        rows = ids.get_indexer(groups[station])
        evidence = neighbor_evidence(grid.searchsorted(times), starts[rows], users[rows], bad)
        blocks.append(
            evidence.assign(station_id=station, alert_time=alert, as_of_time=times, status=states)
        )
    age = pd.Series(ages, index=events.index, name="exact_age_minutes")
    return age, pd.concat(blocks, ignore_index=True)[[*UPDATE_KEYS, "status", *EVIDENCE]]
