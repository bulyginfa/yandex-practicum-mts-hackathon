import json
from pathlib import Path

import pyarrow.parquet as pq
import streamlit as st

st.title("Прогнозы поведения абонентов")
reports = Path(__file__).resolve().parents[1] / "reports"
summary = reports / "user_behavior_final_summary.json"
if not summary.exists():
    st.info("Добавьте в reports итоговую сводку моделей Лили.")
    st.stop()
metrics = json.loads(summary.read_text(encoding="utf-8"))
st.caption("Тестовый период: " + metrics["evaluation"]["test_period"])
left, right = st.columns(2)
left.metric("Средняя абсолютная ошибка длительности", f'{metrics["duration"]["MAE_min"]:.2f} мин')
right.metric("Точность прогноза следующей станции", f'{metrics["next_station"]["Accuracy"]:.2%}')
st.caption(f'Для событий со сменой станции точность составляет {metrics["next_station"]["Change_Accuracy"]:.2%}.')
st.caption("По 100 примеров для каждой задачи. Пользователи могут совпадать. Позиция строки не связывает события двух таблиц.")
choice = st.radio("Примеры тестовых прогнозов", ["Длительность сессии", "Следующая станция"])
name = "duration" if choice == "Длительность сессии" else "station"
path = reports / "predictions" / f"{name}_test_predictions.parquet"
if path.exists():
    batch = next(pq.ParquetFile(path).iter_batches(batch_size=100), None)
    if batch is not None:
        examples = batch.to_pandas()
        if name == "duration" and examples.station_id.isna().any():
            st.info(f"Сессий без текущей станции — {examples.station_id.isna().sum()}. "
                    "Для них прогноз следующей станции недоступен.")
        st.dataframe(examples, hide_index=True)
else:
    st.info(f"Для просмотра примеров добавьте {path.name} в reports/predictions.")
