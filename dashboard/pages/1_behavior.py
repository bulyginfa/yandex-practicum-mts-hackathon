"""Оценка моделей поведения абонентов и прогнозирование новых событий."""

import hashlib
import io
import json
import math
import sys
import time
from pathlib import Path

import pandas as pd
import polars as pl
import pyarrow.parquet as pq
import streamlit as st
from pyarrow import ArrowException


# Пути к артефактам проекта
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DASHBOARD_ROOT = Path(__file__).resolve().parents[1]
BEHAVIOR_ROOT = PROJECT_ROOT / "user_behavior"
REPORTS = DASHBOARD_ROOT / "reports"

MAX_PREDICTION_ROWS = 10_000


def load_summary(path):
    """Проверяем обе задачи до вывода первой метрики."""

    summary = json.loads(path.read_text(encoding="utf-8"))

    duration, station = summary["duration"], summary["next_station"]

    for task in (duration, station):

        if type(task["test_samples"]) is not int or task["test_samples"] <= 0:
            raise ValueError("Неверный размер выборки")

    for key in ("MAE_min", "RMSE_sec", "Bias_sec"):

        value = duration[key]

        if (
            type(value) not in (int, float)
            or not math.isfinite(value)
            or (key != "Bias_sec" and value < 0)
        ):
            raise ValueError(f"Недопустимое значение {key}")

    for key in (
        "Accuracy",
        "Top3_Accuracy",
        "Change_Accuracy",
        "Change_Top3_Accuracy"
    ):

        if type(station[key]) not in (int, float) or not 0 <= station[key] <= 1:
            raise ValueError(f"Недопустимое значение {key}")

    return duration, station


@st.cache_resource
def load_behavior_predictor():
    """Загружает обученные модели прогнозирования поведения."""

    # Подключила пакет прогнозирования из корня проекта
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from user_behavior.src.user_behavior_predictor import (
        UserBehaviorPredictor
    )

    # Загрузила финальные модели и вспомогательные артефакты
    return UserBehaviorPredictor(
        duration_model_dir=BEHAVIOR_ROOT / "models/duration",
        station_model_dir=BEHAVIOR_ROOT / "models/next_station",
        processed_dir=BEHAVIOR_ROOT / "data/processed"
    )


# Настроила страницу
st.set_page_config(
    page_title="Поведение",
    layout="wide"
)

st.title("Прогнозы поведения абонентов")


# Загрузила результаты независимой оценки моделей
try:

    duration, station = load_summary(
        REPORTS / "user_behavior_final_summary.json"
    )

except (OSError, ValueError, KeyError, TypeError, OverflowError):

    st.error(
        "Не удалось прочитать сводку "
        "user_behavior_final_summary.json. "
        "Восстановите файл из комплекта отчетов "
        "о поведении и обновите страницу."
    )

    st.stop()


st.caption(
    "Независимая оценка за октябрь и ноябрь 2014 года"
)

left, middle, right = st.columns(3)

left.metric(
    "Ошибка длительности, MAE",
    f'{duration["MAE_min"]:.2f} мин'
)

middle.metric(
    "Следующая станция, Top-1",
    f'{station["Accuracy"]:.2%}'
)

right.metric(
    "Следующая станция, Top-3",
    f'{station["Top3_Accuracy"]:.2%}'
)

st.caption(
    f'При смене станции Top-1 составляет '
    f'{station["Change_Accuracy"]:.2%}, '
    f'Top-3 — {station["Change_Top3_Accuracy"]:.2%}. '
    f'Всего 633 457 смен.'
)

st.write(
    (
        f'На {duration["test_samples"]:,} сессиях '
        f'RMSE равна {duration["RMSE_sec"] / 60:.2f} мин, '
        f'смещение {duration["Bias_sec"] / 60:.2f} мин. '
        f'Точность станции рассчитана по '
        f'{station["test_samples"]:,} переходам.'
    ).replace(",", " ")
)


# Добавила иллюстративную выборку тестовых прогнозов
st.subheader("Иллюстративная выборка")

st.caption(
    "Для каждой задачи отобраны 100 событий. "
    "Номера строк двух таблиц не связаны."
)

choice = st.radio(
    "Задача",
    ["Длительность сессии", "Следующая станция"],
    horizontal=True
)

name = (
    "duration"
    if choice == "Длительность сессии"
    else "station"
)

path = (
    REPORTS
    / "predictions"
    / f"{name}_test_predictions.parquet"
)

columns = ["station_id", "start_time"]

columns += (
    ["duration_sec", "predicted_duration_sec"]
    if name == "duration"
    else ["next_station_id", "pred_station", "top3_stations"]
)

try:

    examples = pd.read_parquet(
        path,
        columns=columns
    )

    required = (
        columns[1:]
        if name == "duration"
        else columns
    )

    if len(examples) != 100 or examples[required].isna().any().any():

        raise ValueError(
            "Ожидалось 100 примеров с прогнозами"
        )

except (OSError, ValueError, KeyError, ArrowException):

    st.error(
        f"Проверьте файл примеров {path.name} "
        "и повторите передачу отчетов."
    )

    st.stop()


if name == "duration":

    st.info(
        f"Сессий без текущей станции — "
        f"{examples.station_id.isna().sum()}. "
        "Для них недоступен прогноз следующей станции."
    )

else:

    changes = (
        examples.station_id != examples.next_station_id
    ).sum()

    st.caption(
        f"Смен станции — {changes}, "
        f"повторных подключений — {len(examples) - changes}."
    )

st.dataframe(
    examples,
    hide_index=True,
    column_config={
        "start_time": "Начало сессии",
        "station_id": "Текущая станция",
        "duration_sec": "Факт, с",
        "predicted_duration_sec": "Прогноз, с",
        "next_station_id": "Следующая станция",
        "pred_station": "Прогноз",
        "top3_stations": "Три кандидата"
    }
)


# Добавила интерфейс получения новых прогнозов
st.divider()

st.header("Получение новых прогнозов")

st.write(
    "Загрузите Parquet-файл с подготовленными признаками "
    "для прогнозирования длительности интернет-сессии "
    "и следующей базовой станции"
)

st.caption(
    "Требуется 50 входных признаков. "
    "Предобработка исходных событий выполняется отдельно. "
    "Для совместного прогнозирования текущая станция "
    "должна быть известна."
)

uploaded_file = st.file_uploader(
    "Загрузите подготовленные наблюдения",
    type=["parquet"],
    key="behavior_upload"
)


if uploaded_file is not None:

    try:

        # Получила содержимое загруженного файла
        file_content = uploaded_file.getvalue()

        parquet_file = pq.ParquetFile(
            io.BytesIO(file_content)
        )

        row_count = parquet_file.metadata.num_rows

        # Ограничила размер выборки для демонстрационной сборки
        if not 0 < row_count <= MAX_PREDICTION_ROWS:

            raise ValueError(
                "Файл должен содержать от 1 до "
                f"{MAX_PREDICTION_ROWS:,} наблюдений"
            )

        # Загрузила объединенный предиктор
        with st.spinner("Загрузка моделей CatBoost"):

            predictor = load_behavior_predictor()

        # Проверила наличие обязательных признаков
        missing_features = sorted(
            set(predictor.feature_columns)
            - set(parquet_file.schema_arrow.names)
        )

        if missing_features:

            raise ValueError(
                "Отсутствуют обязательные признаки: "
                + ", ".join(missing_features)
            )

        # Загрузила только признаки, необходимые моделям
        data = pl.read_parquet(
            io.BytesIO(file_content),
            columns=predictor.feature_columns
        )

        # Проверила наличие текущей станции
        if data["station_id"].null_count() > 0:

            raise ValueError(
                "Для совместного прогнозирования "
                "текущая станция должна быть известна "
                "у всех наблюдений"
            )

        # Проверила наличие идентификаторов пользователей
        if data["user_id"].null_count() > 0:

            raise ValueError(
                "Идентификаторы пользователей "
                "не должны содержать пропуски"
            )

        st.success(
            f"Загружено наблюдений: {data.height}"
        )

        st.caption(
            f"Входных признаков: {data.width}"
        )

        # Добавила выбор режима прогнозирования
        mode = st.radio(
            "Режим прогнозирования",
            [
                "Одно наблюдение",
                "Все наблюдения"
            ],
            horizontal=True,
            key="behavior_prediction_mode"
        )

        observation = 1

        if mode == "Одно наблюдение":

            observation = st.number_input(
                "Номер наблюдения",
                min_value=1,
                max_value=data.height,
                value=1,
                step=1,
                key="behavior_observation"
            )

        # Связала результаты с текущим файлом и режимом
        result_key = (
            hashlib.sha256(file_content).hexdigest(),
            mode,
            int(observation)
        )

        # Удалила результаты предыдущего запроса при смене параметров
        previous_result = st.session_state.get("behavior_result")

        if (
            previous_result is not None
            and previous_result["key"] != result_key
        ):

            st.session_state.pop("behavior_result", None)

        # Получила прогнозы обеих моделей
        if st.button(
            "Получить прогноз",
            type="primary",
            key="behavior_predict"
        ):

            st.session_state.pop("behavior_result", None)

            with st.spinner("Получение прогнозов CatBoost"):

                started_at = time.perf_counter()

                if mode == "Одно наблюдение":

                    selected_data = data.slice(
                        int(observation) - 1,
                        1
                    )

                    predictions = predictor.predict(
                        selected_data
                    )

                else:

                    predictions = predictor.predict(data)

                elapsed = time.perf_counter() - started_at

                # Проверила соответствие количества прогнозов
                expected_rows = (
                    1
                    if mode == "Одно наблюдение"
                    else data.height
                )

                if predictions.height != expected_rows:

                    raise RuntimeError(
                        "Количество прогнозов не соответствует "
                        "количеству наблюдений"
                    )

                # Сохранила результаты в состоянии сессии
                st.session_state["behavior_result"] = {
                    "key": result_key,
                    "predictions": predictions,
                    "elapsed": elapsed
                }

        saved = st.session_state.get("behavior_result")

        if saved is not None and saved["key"] == result_key:

            predictions = saved["predictions"]

            st.subheader("Результат прогнозирования")

            # Отобразила прогноз для одного события
            if mode == "Одно наблюдение":

                row = predictions.row(
                    0,
                    named=True
                )

                left, middle, right = st.columns(3)

                left.metric(
                    "Длительность сессии",
                    f'{row["predicted_duration_min"]:.2f} мин'
                )

                middle.metric(
                    "Текущая станция",
                    str(row["station_id"])
                )

                right.metric(
                    "Следующая станция",
                    str(row["pred_station"])
                )

                if row["predicted_station_change"]:

                    st.info(
                        "Прогнозируется смена станции"
                    )

                else:

                    st.success(
                        "Прогнозируется сохранение текущей станции"
                    )

                st.subheader("Три станции-кандидата")

                top_stations = pd.DataFrame({
                    "Позиция": list(
                        range(
                            1,
                            len(row["top3_stations"]) + 1
                        )
                    ),
                    "ID станции": row["top3_stations"]
                })

                st.dataframe(
                    top_stations,
                    hide_index=True
                )

                st.caption(
                    f"Номер наблюдения в исходном файле: "
                    f"{observation}"
                )

            # Отобразила результаты пакетного прогнозирования
            else:

                left, middle, right = st.columns(3)

                left.metric(
                    "Количество прогнозов",
                    predictions.height
                )

                middle.metric(
                    "Средняя длительность",
                    f'{predictions["predicted_duration_min"].mean():.2f} мин'
                )

                right.metric(
                    "Прогнозируемые смены станции",
                    int(
                        predictions[
                            "predicted_station_change"
                        ].sum()
                    )
                )

                st.dataframe(
                    predictions.to_pandas(),
                    hide_index=True,
                    column_config={
                        "event_id": "ID строки",
                        "station_id": "Текущая станция",
                        "predicted_duration_sec": "Длительность, с",
                        "predicted_duration_min": "Длительность, мин",
                        "pred_station": "Следующая станция",
                        "top3_stations": "Три кандидата",
                        "predicted_station_change": "Смена станции"
                    }
                )

            st.caption(
                f'Время прогнозирования: '
                f'{saved["elapsed"]:.3f} сек'
            )

            # Подготовила результаты для выгрузки
            buffer = io.BytesIO()

            predictions.write_parquet(buffer)

            st.caption(
                "event_id нумерует строки переданной "
                "в модель выборки с нуля"
            )

            st.download_button(
                label="Скачать прогнозы",
                data=buffer.getvalue(),
                file_name="behavior_predictions.parquet",
                mime="application/octet-stream",
                key="behavior_download"
            )

        # Добавила описание используемых моделей
        with st.expander("Информация об обученных моделях"):

            st.json(
                predictor.get_model_info()
            )

    except Exception as error:

        st.session_state.pop("behavior_result", None)

        st.error(
            f"Не удалось получить прогноз: {error}"
        )

else:

    st.session_state.pop("behavior_result", None)
