"""Оценка на полном тесте и две независимые иллюстрации."""

import json
import math
from pathlib import Path

import pandas as pd
import streamlit as st
from pyarrow import ArrowException


def load_summary(path):
    """Проверяем обе задачи до вывода первой метрики."""
    summary = json.loads(path.read_text(encoding="utf-8"))
    duration, station = summary["duration"], summary["next_station"]
    for task in (duration, station):
        if type(task["test_samples"]) is not int or task["test_samples"] <= 0:
            raise ValueError("Неверный размер выборки")
    for key in ("MAE_min", "RMSE_sec", "Bias_sec"):
        value = duration[key]
        if type(value) not in (int, float) or not math.isfinite(value) or (key != "Bias_sec" and value < 0):
            raise ValueError(f"Недопустимое значение {key}")
    for key in ("Accuracy", "Top3_Accuracy", "Change_Accuracy", "Change_Top3_Accuracy"):
        if type(station[key]) not in (int, float) or not 0 <= station[key] <= 1:
            raise ValueError(f"Недопустимое значение {key}")
    return duration, station

st.set_page_config(page_title="Поведение", layout="wide")
st.title("Прогнозы поведения абонентов")
reports = Path(__file__).resolve().parents[1] / "reports"
try:
    duration, station = load_summary(reports / "user_behavior_final_summary.json")
except (OSError, ValueError, KeyError, TypeError, OverflowError):
    st.error("Не удалось прочитать сводку user_behavior_final_summary.json. "
             "Восстановите файл из комплекта отчётов о поведении и обновите страницу.")
    st.stop()
st.caption("Независимая оценка за октябрь и ноябрь 2014 года")
left, middle, right = st.columns(3)
left.metric("Ошибка длительности, MAE", f'{duration["MAE_min"]:.2f} мин')
middle.metric("Следующая станция, Top-1", f'{station["Accuracy"]:.2%}')
right.metric("Следующая станция, Top-3", f'{station["Top3_Accuracy"]:.2%}')
st.caption(f'При смене станции Top-1 составляет {station["Change_Accuracy"]:.2%}, '
           f'Top-3 — {station["Change_Top3_Accuracy"]:.2%}. Всего 633 457 смен.')
st.write(f'На {duration["test_samples"]:,} сессиях RMSE равна {duration["RMSE_sec"] / 60:.2f} мин, '
         f'смещение {duration["Bias_sec"] / 60:.2f} мин. Точность станции рассчитана по '
         f'{station["test_samples"]:,} переходам.'.replace(",", " "))
st.subheader("Иллюстративная выборка")
st.caption("Для каждой задачи отобраны 100 событий. Номера строк двух таблиц не связаны.")
choice = st.radio("Задача", ["Длительность сессии", "Следующая станция"], horizontal=True)
name = "duration" if choice == "Длительность сессии" else "station"
path = reports / "predictions" / f"{name}_test_predictions.parquet"
columns = ["station_id", "start_time"]
columns += (["duration_sec", "predicted_duration_sec"] if name == "duration"
            else ["next_station_id", "pred_station", "top3_stations"])
try:
    examples = pd.read_parquet(path, columns=columns)
    required = columns[1:] if name == "duration" else columns
    if len(examples) != 100 or examples[required].isna().any().any():
        raise ValueError("Ожидалось 100 примеров с прогнозами")
except (OSError, ValueError, KeyError, ArrowException):
    st.error(f"Проверьте файл примеров {path.name} и повторите передачу отчётов.")
    st.stop()
if name == "duration":
    st.info(f"Сессий без текущей станции — {examples.station_id.isna().sum()}. "
            "Для них недоступен прогноз следующей станции.")
else:
    changes = (examples.station_id != examples.next_station_id).sum()
    st.caption(f"Смен станции — {changes}, повторных подключений — {len(examples) - changes}.")
st.dataframe(examples, hide_index=True, column_config={
    "start_time": "Начало сессии", "station_id": "Текущая станция", "duration_sec": "Факт, с",
    "predicted_duration_sec": "Прогноз, с", "next_station_id": "Следующая станция",
    "pred_station": "Прогноз", "top3_stations": "Три кандидата",
})
