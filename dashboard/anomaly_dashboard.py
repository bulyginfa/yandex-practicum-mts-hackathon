"""Июньские сигналы по доступным данным. Один ключ соответствует одной сессии."""

from pathlib import Path

import pandas as pd
import streamlit as st
from pyarrow import ArrowException

st.set_page_config(page_title="Аномалии", layout="wide")
st.title("Нетипичное поведение абонентов")
st.info("Июнь 2014 года · Без разметки нельзя оценить точность. Сигнал указывает на повод для проверки.")
source = Path(__file__).resolve().parent / "reports/anomalies/june_holdout_scores.parquet"
labels = {
    "legacy_rule": "Расстояние и пауза", "if_flag": "Isolation Forest",
    "fast_move": "Быстрое перемещение", "rare_route": "Редкий маршрут",
    "frequent_switch": "Частые переключения", "unusual_duration": "Необычная длительность",
}
# Число стартов в исходной выборке включает и 780 сессий, не завершённых к 1 июля.
periods = {
    "10–15 июня": ("2014-06-10", "2014-06-16", 252_649),
    "16–30 июня": ("2014-06-16", "2014-07-01", 619_312),
}


class InvalidReport(ValueError):
    """Причина, которую можно показать пользователю без данных сессии."""


@st.cache_data(show_spinner=False)
def load_scores(path, modified):
    times = ["start_time", "duration_known_at", "movement_known_at"]
    values = ["distance_km", "gap_seconds", "duration_seconds", "switch_count"]
    data = pd.read_parquet(path, columns=["event_key", *times, *values, *labels])
    # Проверяем весь отчёт до деления на периоды, чтобы поймать и повторы между ними.
    keys = data.pop("event_key")
    if not pd.api.types.is_integer_dtype(keys) or keys.isna().any() or not keys.is_unique:
        raise InvalidReport("В столбце event_key нужен уникальный целочисленный ключ для каждой сессии")
    if not all(pd.api.types.is_datetime64_dtype(data[key]) for key in times) or data.start_time.isna().any():
        raise InvalidReport("Неверное время сессии")
    if not all(pd.api.types.is_bool_dtype(data[key]) for key in labels):
        raise InvalidReport("Неверный формат причин")
    if not all(pd.api.types.is_numeric_dtype(data[key]) for key in values):
        raise InvalidReport("Неверный формат характеристик сессий")
    return data


try:
    scores = load_scores(source, source.stat().st_mtime_ns)
except InvalidReport as error:
    st.error(f"{error}. Восстановите июньский отчёт {source.name}.")
    st.stop()
except (OSError, ValueError, KeyError, ArrowException):
    st.error("Проверьте июньский отчёт june_holdout_scores.parquet и повторите передачу данных.")
    st.stop()

period = st.radio("Начало сессии", list(periods), horizontal=True)
start, stop, expected_sessions = periods[period]
frame = scores.loc[scores.start_time.between(start, stop, inclusive="left")]
days = pd.date_range(start, stop, inclusive="left")
missing = days.difference(frame.start_time.dt.normalize())
if not frame.empty and not missing.empty:
    dates = ", ".join(missing.strftime("%d.%m"))
    st.warning(f"В отчёте за {period} отсутствуют даты {dates}. Восстановите полный отчёт {source.name}.")
    st.stop()
if len(frame) != expected_sessions:
    st.warning(f"За {period} в отчёте найдено {len(frame)} сессий, ожидалось {expected_sessions}. "
               f"Выберите другой период или восстановите полный отчёт {source.name}.")
    st.stop()
if not frame.movement_known_at.count() or not frame.duration_known_at.count():
    st.warning(f"Недостаточно данных за {period}. Выберите другой период или восстановите "
               "полный отчёт june_holdout_scores.parquet.")
    st.stop()
choices = st.multiselect("Причины сигнала", list(labels.values()), default=list(labels.values()))
logic = st.radio("Совпадение причин", ["Хотя бы одна", "Все выбранные"], horizontal=True)
keys = [key for key, title in labels.items() if title in choices]
if not keys:
    st.warning("Выберите хотя бы одну причину.")
    st.stop()
signals = frame[keys].fillna(False)
both = logic == "Все выбранные"
selected = signals.all(axis=1) if both else signals.any(axis=1)
events = frame.loc[selected]
# Отдельно считаем сигналы, которые уже можно было увидеть до конца периода.
known = signals.copy()
for key in keys:
    known_at = "duration_known_at" if key == "unusual_duration" else "movement_known_at"
    known[key] &= frame[known_at] < stop
known_count = (known.all(axis=1) if both else known.any(axis=1)).sum()


def fmt(n):
    return f"{n:,}".replace(",", " ")


left, middle, right = st.columns(3)
left.metric("Уникальные сигналы", fmt(len(events)))
middle.metric("Пригодные переходы", fmt(frame.movement_known_at.count()))
right.metric("Завершённые сессии", fmt(frame.duration_known_at.count()))
st.caption(f"Сигналы сгруппированы по началу сессии. К концу выбранного периода были известны "
           f"{fmt(known_count)} из {fmt(len(events))} сигналов.")
st.caption("Сессию с несколькими причинами считаем один раз. Для доли сигналов по длительности берём "
           "завершённые сессии, для остальных причин — пригодные переходы. Для части из них пока мало истории.")
stats = []
for key in keys:
    total = frame["duration_known_at" if key == "unusual_duration" else "movement_known_at"].count()
    available = frame[key].count()
    hits = int(frame[key].sum())
    stats.append({"Причина": labels[key], "Сигналы": hits, "Доля, %": round(100 * hits / total, 2),
                  "Доступно": available, "Нет данных": total - available, "Всего": total})
st.dataframe(pd.DataFrame(stats), hide_index=True)
st.subheader("Сигналы по дням")
daily = events.groupby(events.start_time.dt.normalize()).size().reindex(days, fill_value=0)
st.bar_chart(daily.rename("События, шт."), height=215, color="#cb3037")
st.subheader("Примеры сессий")
example = events.sort_values("start_time").head(100).copy()
example["Причины"] = example.apply(
    lambda row: ", ".join(labels[k] for k in keys if pd.notna(row[k]) and row[k]), axis=1
) if not example.empty else ""
columns = {"start_time": "Начало", "distance_km": "Расстояние, км", "gap_seconds": "Пауза, с",
           "duration_seconds": "Длительность, с", "switch_count": "Смен за 10 мин", "Причины": "Причины"}
example = example[list(columns)].round({"distance_km": 2, "gap_seconds": 2, "duration_seconds": 2})
st.dataframe(example.rename(columns=columns), hide_index=True)
st.caption("Расстояние измерено между точками подключения. Длительность известна только после завершения сессии.")
