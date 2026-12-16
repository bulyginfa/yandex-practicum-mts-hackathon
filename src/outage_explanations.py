"""Пояснения к готовым срезам. Правила не участвуют в расчёте прогноза."""

import pandas as pd

from .outage_timeline import EVIDENCE, KEYS, MINUTES, RISK, UPDATE_KEYS

# Числа для исходных гипотез зафиксированы в момент сигнала.
SIGNAL_FIELDS = [
    "previous_users_new_to_neighbors_2h",
    "unique_users_previous_2h",
    "neighbor_load_change",
    "usual_starts_1h",
    "active_neighbors",
    "nearby_neighbors",
]
TIMELINE_FIELDS = [
    *UPDATE_KEYS,
    "status",
    *EVIDENCE,
    "elapsed_since_alert_minutes",
    "model_version",
    "is_high_priority",
    "conditional_fallback",
    "gap_origin",
    "elapsed_gap_minutes",
    MINUTES,
    RISK,
    "predicted_total_gap_minutes",
    "expected_next_session_at",
    "is_new_escalation",
    "first_high_at",
]
FLAGS = ["possible_shift", "rare_starts", "local_silence", "area_decline"]
DEFAULT_RULES = dict(min_new_users=1, min_load_change=0.0, usual_starts_limit=1.0, area_percent=50)
TERMINAL = {
    "closed": "Зарегистрировано новое подключение. Наблюдение завершено.",
    "data_gap": "Общий пропуск данных. Сначала проверьте регистрацию сессий в сети.",
    "censored": "Период наблюдения закончился. Время следующего подключения неизвестно.",
}


def _reasons(row: dict, rules: dict) -> dict:
    alert = pd.Timestamp(row["alert_time"])
    now = pd.Timestamp(row["as_of_time"])
    if not alert <= now:
        raise ValueError("Срез не может предшествовать первому сигналу")
    status = row["status"]
    codes, times, parts = [], [], []

    def add(code, measured_at, text):
        codes.append(code)
        times.append(measured_at)
        parts.append(f"{measured_at:%d.%m %H:%M} — {text}")

    if status in TERMINAL:
        add(status, now, TERMINAL[status])
    elif status in ("open", "long_observed"):
        new = row.get("previous_users_new_to_neighbors_2h")
        change = row.get("neighbor_load_change")
        starts = row.get("usual_starts_1h")
        if (
            pd.notna(new)
            and new >= rules["min_new_users"]
            and pd.notna(change)
            and change > rules["min_load_change"]
        ):
            add(
                "possible_shift",
                alert,
                f"У соседей появились прежние абоненты станции ({new:.0f}), "
                "которых там не видели в предыдущие два часа. "
                f"Средняя нагрузка выросла на {change:.3g} пользователя. "
                "Возможно перераспределение нагрузки.",
            )
        if pd.notna(starts) and starts < rules["usual_starts_limit"]:
            add(
                "rare_starts",
                alert,
                f"В этот час обычно мало подключений ({starts:.3g} за час). "
                "Ожидание может затянуться.",
            )
        active = row.get("active_neighbors_1h")
        if pd.notna(active) and active >= 3:
            add(
                "local_silence",
                now,
                f"За последний час активны соседние станции ({active:.0f}), "
                "а здесь новых подключений нет. Проверьте станцию и регистрацию сессий.",
            )
        # В below_* уже посчитаны одни и те же соседи за два получаса
        # с ненулевой нормой и без общего провала регистрации.
        percent = rules["area_percent"]
        comparable = row.get("comparable_neighbors")
        below = row.get(f"below_{percent}")
        if pd.notna(comparable) and pd.notna(below) and 3 <= below <= comparable:
            add(
                "area_decline",
                now,
                f"У {below:.0f} из {comparable:.0f} соседей нагрузка ниже {percent}% "
                "обычной в обоих последних получасах. Проверьте активность в районе.",
            )
        if not codes:
            add(
                "unknown",
                now,
                "Причина неясна. Проверьте станцию и регистрацию сессий.",
            )
    else:
        raise ValueError(f"Неизвестный статус среза {status!r}")
    return {
        **{flag: flag in codes for flag in FLAGS},
        "reason_codes": codes,
        "evidence_as_of": times,
        "reason": " ".join(parts),
    }


def explain_update(row: dict, rules: dict) -> dict:
    """Добавить пояснение к срезу replay с исходными показателями станции.

    Время для каждого кода хранится на той же позиции в evidence_as_of.
    В выдачу попадают только разрешённые поля, в том числе числовые основания.
    """
    safe = {k: row[k] for k in TIMELINE_FIELDS + SIGNAL_FIELDS if k in row}
    return {**safe, **_reasons(safe, {**DEFAULT_RULES, **rules})}


def explain_history(updates: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    """Присоединить только наблюдения первого сигнала, сохранив типы и порядок срезов."""
    if updates[UPDATE_KEYS].isna().any().any() or updates.duplicated(UPDATE_KEYS).any():
        raise ValueError("Пропуск или повтор ключа среза")
    fields = [k for k in SIGNAL_FIELDS if k in events]
    history = updates[[k for k in TIMELINE_FIELDS if k in updates]].merge(
        events[KEYS + fields],
        on=KEYS,
        how="left",
        validate="many_to_one",
        indicator=True,
    )
    if not history.pop("_merge").eq("both").all():
        raise ValueError("Нет первичного сигнала для одного из срезов")
    reasons = [_reasons(row, DEFAULT_RULES) for row in history.to_dict("records")]
    columns = [*FLAGS, "reason_codes", "evidence_as_of", "reason"]
    return pd.concat([history, pd.DataFrame(reasons, columns=columns)], axis=1)
