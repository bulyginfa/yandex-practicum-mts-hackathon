"""Признаки рассчитываются до добавления текущего события в личную историю."""

import numpy as np
import pandas as pd

from .transitions import CUTOFF, normalize

FLAGS = ("legacy_rule", "if_flag", "fast_move", "rare_route", "frequent_switch", "unusual_duration")


def legacy(km, seconds):
    """Исходное правило с открытой нижней границей паузы."""
    return (km >= 10) & (seconds > 0) & (seconds <= 30)


def fast(km, seconds, speed=3000):
    """Сравнение без деления позволяет безопасно обработать нулевую паузу."""
    return (km >= 10) & (seconds > 0) & (km * 3600 >= speed * seconds)


def fit_rules(history: pd.DataFrame) -> dict:
    """Зафиксировать проверяемые гипотезы на периоде разработки."""
    if history.empty or history.start_time.ge(CUTOFF).any():
        raise ValueError("Для настройки нужны сессии до 10 июня")
    return dict(speed=3000, min_routes=10, max_share=0.05, switches=3,
                minutes=10, min_completed=100, quantile=0.01)


def _movements(pairs: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """Только однозначные смены с положительной паузой входят в историю маршрутов."""
    moves = pairs.loc[pairs.apparent_kmh.notna() & pairs.distance_km.gt(0)].copy()
    moves["legacy_rule"] = legacy(moves.distance_km, moves.gap_seconds)
    moves["fast_move"] = fast(moves.distance_km, moves.gap_seconds, rules["speed"])
    origin = ["user_id", "previous_latitude", "previous_longitude"]
    departures = moves.groupby(origin, sort=False).cumcount()
    repeated = moves.groupby(origin + ["latitude", "longitude"], sort=False).cumcount()
    moves["departures"] = departures
    moves["route_share"] = repeated / departures.where(departures.gt(0))
    moves["rare_route"] = moves.route_share.le(rules["max_share"]).astype("boolean").where(
        departures.ge(rules["min_routes"])
    )
    moves["switch_count"] = 0
    if not moves.empty:
        # После сортировки по пользователю и времени порядок совпадает с rolling.
        counts = moves.groupby("user_id", sort=False).rolling(
            f"{rules['minutes']}min", on="start_time"
        ).distance_km.count()
        moves["switch_count"] = counts.to_numpy(dtype=int)
    moves["frequent_switch"] = moves.switch_count.ge(rules["switches"])
    prev = moves.groupby("user_id", sort=False)
    moves["return_trip"] = (
        moves.previous_start_time.eq(prev.start_time.shift())
        & moves.latitude.eq(prev.previous_latitude.shift())
        & moves.longitude.eq(prev.previous_longitude.shift())
    )
    return moves.drop(columns=["user_id", "start_time", "end_time", "latitude", "longitude"])


def _durations(rows: pd.DataFrame, rules: dict, as_of: pd.Timestamp | None) -> pd.DataFrame:
    """Для всей группы одинаковых окончаний использовать историю до первого."""
    valid = rows.end_time.ge(rows.start_time)
    if as_of is not None:
        valid &= rows.end_time.le(as_of)
    done = rows.loc[valid, ["event_key", "user_id", "start_time", "end_time"]].copy()
    done = done.sort_values(["user_id", "end_time"], ignore_index=True)
    done["duration_seconds"] = (done.end_time - done.start_time).dt.total_seconds()
    bounds = ["user_id", "end_time"]
    if not done.empty:
        # Один индекс предшествующего среза на все завершения в ту же секунду.
        first = done.groupby(bounds, sort=False).duration_seconds.transform("cumcount")
        idx = np.arange(len(done)) - first.to_numpy()
        series = done.groupby("user_id", sort=False).duration_seconds
        history = series.expanding(min_periods=rules["min_completed"])
        for column, q in (("low", rules["quantile"]), ("high", 1 - rules["quantile"])):
            prior = history.quantile(q).groupby(level=0, sort=False).shift().to_numpy()
            done[column] = prior[idx]
    else:
        done["low"] = done["high"] = np.nan
    done["unusual_duration"] = (~done.duration_seconds.between(done.low, done.high)).astype(
        "boolean"
    ).where(done.low.notna())
    return done.rename(columns={"end_time": "duration_known_at"})[
        ["event_key", "duration_known_at", "duration_seconds", "low", "high", "unusual_duration"]
    ]


def score_events(sessions: pd.DataFrame, pairs: pd.DataFrame, rules: dict,
                 *, as_of: pd.Timestamp | None = None) -> pd.DataFrame:
    """Одна строка на сессию. Недостаток данных отличается от отсутствия сигнала."""
    rows = normalize(sessions)
    if as_of is not None:
        rows = rows.loc[rows.start_time.le(as_of)]
        pairs = pairs.loc[pairs.start_time.le(as_of)]
    moves = _movements(pairs, rules)
    done = _durations(rows, rules, as_of)
    result = rows.merge(moves, how="left", on="event_key", validate="1:1").merge(
        done, how="left", on="event_key", validate="1:1"
    )
    result["movement_known_at"] = result.start_time.where(result.apparent_kmh.notna())
    result["rule_flag"] = result.legacy_rule.astype("boolean")
    if "if_flag" not in result:
        result["if_flag"] = pd.NA
    for name in FLAGS:
        result[name] = result[name].astype("boolean")
        result[f"{name}_eligible"] = result[name].notna()
    result["reasons"] = ""
    for name in FLAGS:
        marked = result[name].fillna(False)
        result.loc[marked, "reasons"] += name + ","
    result["reasons"] = result.reasons.str.rstrip(",")
    return result
