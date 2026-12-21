import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from pyarrow import ArrowException


def load_metrics(path):
    metrics = json.loads(path.read_text(encoding="utf-8"))
    metadata = json.loads(path.with_name("model_metadata.json").read_text(encoding="utf-8"))
    rows = metrics["test"]
    model, base = metrics["model_name"], metrics["reference_baseline"]
    if (not isinstance(rows, list) or model not in ("lightgbm_tuned_25", "lightgbm_tuned_50")
            or model != metadata["model_name"] or base != "persistence"):
        raise ValueError("Неверная сводка моделей")
    for row in rows:
        if not isinstance(row["model"], str) or type(row["observations"]) is not int or row["observations"] <= 0:
            raise ValueError("Неверная модель или число интервалов")
        for field in ("mae", "rmse", "mae_zero", "mae_positive", "rmse_positive"):
            value = row[field]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Недопустимое значение {field}")
    table = pd.DataFrame(rows).set_index("model")
    if not table.index.is_unique:
        raise ValueError("Названия моделей повторяются")
    if table.loc[base, "mae"] == 0:
        raise ValueError("При нулевой ошибке базового прогноза относительное снижение не определено")
    return table, table.loc[model, "mae"], table.loc[base, "mae"]


def load_stations(path: Path, station_count: int) -> pd.DataFrame:
    """Справочник должен однозначно задавать признаки всех известных станций."""
    stations = pd.read_parquet(path, columns=["station_id", "latitude", "longitude", "inside_region"])
    if (len(stations) != station_count or stations.isna().any().any()
            or not pd.api.types.is_integer_dtype(stations.station_id) or not stations.station_id.is_unique
            or not stations.inside_region.isin([0, 1]).all()
            or not stations.latitude.between(-90, 90).all()
            or not stations.longitude.between(-180, 180).all()):
        raise ValueError("Неполный или некорректный справочник станций.")
    return stations.set_index("station_id")


def validate_context(frame: pd.DataFrame, stations: pd.DataFrame) -> None:
    """Проверяем подписи прогноза по признакам во всех строках до выбора станции."""
    if not frame.station_id.isin(stations.index).all():
        raise ValueError("В station_id есть номера, которых нет в справочнике станций.")
    times = frame.interval_start.dt
    # В Polars понедельник имеет номер 1, в pandas — 0.
    weekday = times.day_of_week + 1
    expected = {
        "hour": times.hour,
        "half_hour_slot": times.hour * 2 + times.minute // 30,
        "day_of_week": weekday,
        "is_weekend": weekday >= 6,
        "latitude": frame.station_id.map(stations.latitude),
        "longitude": frame.station_id.map(stations.longitude),
        "inside_region": frame.station_id.map(stations.inside_region),
    }
    for name, reference in expected.items():
        if (name not in frame or not pd.api.types.is_numeric_dtype(frame[name])
                or frame[name].isna().any()):
            raise ValueError(f"Укажите числовой признак {name} без пропусков.")
        values = frame[name]
        # В демопримере координаты уже приведены к точности входа LightGBM.
        if name in ("latitude", "longitude"):
            values, reference = values.astype("float32"), reference.astype("float32")
        if not values.eq(reference).all():
            source = "справочнику станций" if name in stations else "началу интервала interval_start"
            raise ValueError(f"Признак {name} не соответствует {source}.")


st.set_page_config(page_title="Нагрузка", layout="wide")

root = Path(__file__).resolve().parents[1]
model_dir = root / "models" / "tower_load"
st.title("Нагрузка базовых станций")
try:
    results, mae, baseline = load_metrics(model_dir / "metrics.json")
except (OSError, ValueError, KeyError, TypeError, OverflowError):
    st.error("Не удалось прочитать результаты прогноза нагрузки. Восстановите metrics.json "
             "и model_metadata.json в models/tower_load из одной сборки и обновите страницу.")
    st.stop()
st.write("Модель прогнозирует среднее число одновременно подключённых пользователей на следующий получасовой интервал.")
st.subheader("Качество на тестовой выборке")
left, right = st.columns(2)
left.metric("Средняя абсолютная ошибка", f"{mae:.4f}")
right.metric("Снижение MAE к прошлому получасу", f"{100 * (1 - mae / baseline):.2f}%")
st.caption("Ошибки измерены в среднем числе активных пользователей за получасовой интервал.")
names = {"zero": "Ноль", "seasonal_48": "Тот же получас вчера",
         "persistence": "Прошлый получас", "lightgbm_tuned_25": "LightGBM", "lightgbm_tuned_50": "LightGBM"}
st.dataframe(results[["observations", "mae", "rmse", "mae_zero", "mae_positive", "rmse_positive"]]
             .rename(index=names, columns={"observations": "Интервалы", "mae": "MAE", "rmse": "RMSE",
                                            "mae_zero": "MAE при нуле", "mae_positive": "MAE выше нуля",
                                            "rmse_positive": "RMSE выше нуля"}).round(5))

st.subheader("Прогноз по подготовленным признакам")
sample = st.file_uploader("Выбери небольшой Parquet с признаками одной или нескольких станций", type="parquet")
demo = root / "examples/tower_load_demo.parquet"
if sample is None and st.checkbox("Показать пример для станции №1500 за 1 октября", value=True):
    sample = demo
if sample is not None:
    from sys import path
    if str(root) not in path:
        path.insert(0, str(root))
    try:
        from lightgbm.basic import LightGBMError
        from src.tower_load import TowerLoadPredictor
    except ImportError:
        st.error("Для прогноза установите зависимости из requirements.txt в корне проекта.")
        st.stop()
    except OSError:
        st.error("Не удалось загрузить системные библиотеки LightGBM. Проверьте установку "
                 "OpenMP (libomp на macOS, libgomp1 в Debian и Ubuntu) и перезапустите приложение.")
        st.stop()

    @st.cache_resource
    def load_model(folder, modified):
        return TowerLoadPredictor(model_dir=folder)

    try:
        files = ("model_metadata.json", "feature_config.json", "lightgbm_tower_load.txt")
        predictor = load_model(model_dir, tuple((model_dir / name).stat().st_mtime_ns for name in files))
    except (OSError, KeyError, TypeError, ValueError, LightGBMError):
        st.error("Проверьте файлы модели и признаков в models/tower_load и повторите передачу данных.")
        st.stop()

    try:
        mapping = load_stations(root / "examples/station_mapping.parquet", predictor.feature_config["station_count"])
    except (OSError, KeyError, TypeError, ValueError, ArrowException):
        st.error("Восстановите справочник examples/station_mapping.parquet из той же сборки, что и модель.")
        st.stop()

    try:
        frame = pd.read_parquet(sample)
        if frame.empty or not {"station_id", "interval_start"}.issubset(frame):
            raise ValueError("Нужны номер станции и время начала интервала.")
        # Проверяем все строки до выбора станции, чтобы пропущенные ключи не исчезали при фильтрации.
        if not pd.api.types.is_integer_dtype(frame.station_id) or frame.station_id.isna().any():
            raise ValueError("Для каждой строки укажите целочисленный номер станции.")
        times = frame.interval_start
        if (not pd.api.types.is_datetime64_dtype(times) or times.isna().any()
                or not times.eq(times.dt.floor("30min")).all()):
            raise ValueError("Укажите начало получаса без часового пояса, в 00 или 30 минут.")
        if frame.duplicated(["station_id", "interval_start"]).any():
            raise ValueError("У станции повторяется время прогноза.")
        validate_context(frame, mapping)
        if "avg_concurrent_users" in frame:
            actual = frame.avg_concurrent_users
            if (not pd.api.types.is_numeric_dtype(actual) or pd.api.types.is_bool_dtype(actual)
                    or actual.isna().any() or not np.isfinite(actual).all() or (actual < 0).any()):
                raise ValueError("Фактическая нагрузка должна содержать конечные неотрицательные числа.")
        stations = sorted(frame.station_id.unique().tolist())
        station = st.selectbox("Станция", stations)
        frame = frame.loc[frame.station_id == station].sort_values("interval_start").reset_index(drop=True)
        predictions = predictor.predict(frame)
    except (TypeError, ValueError, OSError, ArrowException, LightGBMError) as error:
        st.error(f"Проверьте Parquet с признаками нагрузки. {error}")
        st.stop()
    context = [name for name in ("station_id", "interval_start", "avg_concurrent_users") if name in frame]
    display = frame[context].copy()
    display["Прогноз нагрузки"] = predictions
    figure = go.Figure()
    for name, label, color in [("Прогноз нагрузки", "Прогноз", "#c82035"),
                               ("avg_concurrent_users", "Факт", "#17687e")]:
        if name in display:
            figure.add_scatter(x=display.interval_start.tolist(), y=display[name].tolist(),
                               name=label, mode="lines+markers", line_color=color)
    figure.update_layout(title=f"Станция №{station} · {len(display)} интервалов",
                         xaxis_title="Начало получаса", yaxis_title="Активные пользователи, чел.",
                         margin=dict(l=12, r=12, t=55, b=24), height=335)
    st.plotly_chart(figure, config={"displayModeBar": False})
    st.dataframe(display, hide_index=True, column_config={"station_id": "Станция",
                 "interval_start": "Начало получаса", "avg_concurrent_users": "Факт"})
