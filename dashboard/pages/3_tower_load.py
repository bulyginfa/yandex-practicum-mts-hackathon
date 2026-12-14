import json
from pathlib import Path

import pandas as pd
import streamlit as st

root = Path(__file__).resolve().parents[1]
model_dir = root / "models" / "tower_load"
metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
results = pd.DataFrame(metrics["test"]).set_index("model")
mae = results.loc[metrics["model_name"], "mae"]
baseline = results.loc[metrics["reference_baseline"], "mae"]

st.title("Нагрузка базовых станций")
st.write("Модель прогнозирует среднее число одновременно подключённых пользователей на следующий получасовой интервал.")
st.subheader("Качество на тестовой выборке")
left, right = st.columns(2)
left.metric("Средняя абсолютная ошибка", f"{mae:.4f}")
right.metric("Снижение ошибки относительно последнего значения", f"{100 * (1 - mae / baseline):.2f}%")
st.dataframe(results[["observations", "mae", "rmse"]].rename(columns={"observations": "Наблюдения", "mae": "MAE", "rmse": "RMSE"}))

st.subheader("Прогноз по подготовленным признакам")
sample = st.file_uploader("Выбери небольшой Parquet с признаками одной или нескольких станций", type="parquet")
if sample is not None:
    from sys import path
    if str(root) not in path:
        path.insert(0, str(root))
    try:
        from src.tower_load import TowerLoadPredictor
    except ImportError:
        st.error("Для прогноза установи зависимости из requirements-tower-load.txt.")
        st.stop()

    @st.cache_resource
    def load_model():
        return TowerLoadPredictor()

    try:
        frame = pd.read_parquet(sample)
        predictions = load_model().predict(frame)
    except (TypeError, ValueError, OSError) as error:
        st.error(str(error))
        st.stop()
    context = [name for name in ("station_id", "interval_start", "avg_concurrent_users") if name in frame]
    display = frame[context].copy()
    display["Прогноз нагрузки"] = predictions
    st.dataframe(display, hide_index=True)
