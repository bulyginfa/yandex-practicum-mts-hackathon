"""Охват правил и чувствительность на истории до 10 июня."""

import pandas as pd

from .anomaly_rules import FLAGS, score_events
from .transitions import CUTOFF


def summarize(rows: pd.DataFrame) -> dict:
    """Для длительности знаменатель — завершения, для движения — пригодные смены."""
    if not rows.event_key.is_unique:
        raise ValueError("Повтор события при подсчёте сигналов")
    stats = {"unique_flags": int(rows[list(FLAGS)].any(axis=1).sum())}
    for name in FLAGS:
        col = "duration_known_at" if name == "unusual_duration" else "movement_known_at"
        total = int(rows[col].notna().sum())
        eligible = int(rows[name].count())
        flags = int(rows[name].sum())
        stats[name] = dict(total=total, eligible=eligible, missing=total - eligible,
                           flags=flags, share=flags / total if total else None,
                           coverage=eligible / total if total else None)
    return stats


def sensitivity(history: pd.DataFrame, pairs: pd.DataFrame, rules: dict) -> pd.DataFrame:
    """Каждый вариант меняет только один порог."""
    if history.start_time.ge(CUTOFF).any():
        raise ValueError("Настройка после 9 июня запрещена")
    options = [
        ("speed", 2000, "fast_move"), ("min_routes", 20, "rare_route"),
        ("max_share", 0.01, "rare_route"), ("switches", 4, "frequent_switch"),
        ("quantile", 0.025, "unusual_duration"),
    ]
    cutoff = CUTOFF - pd.Timedelta(microseconds=1)
    baseline = summarize(score_events(history, pairs, rules, as_of=cutoff))
    result = []
    for key, value, flag in options:
        other = summarize(score_events(history, pairs, rules | {key: value}, as_of=cutoff))
        for setting, stats in ((rules[key], baseline), (value, other)):
            result.append(dict(parameter=key, value=setting, signal=flag, **stats[flag]))
    return pd.DataFrame(result)


def boundary_examples(rows: pd.DataFrame, flag: str, rules: dict) -> pd.DataFrame:
    """Выбрать ближайший к порогу пример с каждой стороны без ID и координат."""
    valid = rows[flag].notna()
    if flag in ("fast_move", "legacy_rule"):
        valid &= rows.distance_km.ge(10)
    if flag == "unusual_duration":
        lower = rows.duration_seconds - rows.low
        upper = rows.high - rows.duration_seconds
        value = rows.duration_seconds
        target = rows.low.where(lower.abs() <= upper.abs(), rows.high)
    else:
        column, target = {
            "legacy_rule": ("gap_seconds", 30),
            "if_flag": ("if_score", 0),
            "fast_move": ("apparent_kmh", rules["speed"]),
            "rare_route": ("route_share", rules["max_share"]),
            "frequent_switch": ("switch_count", rules["switches"]),
        }[flag]
        value = rows[column]
    examples = pd.DataFrame({"reason": flag, "marked": rows[flag], "value": value,
                             "threshold": target, "delta": (value - target).abs()})
    return examples.loc[valid].sort_values("delta", kind="stable").drop_duplicates("marked")
