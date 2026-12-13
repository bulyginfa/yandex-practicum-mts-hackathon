import sys
import time
from pathlib import Path

import numpy as np
import polars as pl


# Подключила корневую папку проекта
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.user_behavior_predictor import UserBehaviorPredictor


def main():

    start = time.perf_counter()

    # Загрузила обе обученные модели
    predictor = UserBehaviorPredictor()

    print("Информация о моделях:")

    for name, info in predictor.get_model_info().items():
        print(f"\n{name}: {info}")

    print(
        f"\nВремя загрузки моделей: "
        f"{time.perf_counter() - start:.2f} сек"
    )

    # Определила размер проверочной выборки
    check_size = 1000

    # Загрузила тестовые наблюдения с известными станциями
    test_data = (
        pl.scan_parquet(
            ROOT / "data" / "processed"
            / "next_station_dataset.parquet"
        )
        .filter(pl.col("split") == "test")
        .sort(["user_id", "start_time"])
        .head(check_size)
        .collect()
    )

    # Оставила только входные признаки
    input_data = test_data.select(
        predictor.feature_columns
    )

    # Получила совместные прогнозы
    start = time.perf_counter()

    predictions = predictor.predict(input_data)

    prediction_time = time.perf_counter() - start

    # Получила прогнозы отдельных моделей
    duration_predictions = predictor.predict_duration(
        input_data
    )

    station_predictions = predictor.predict_next_station(
        input_data
    )

    # Проверила совместный прогноз одного события
    single_prediction = predictor.predict_one(
        input_data.row(0, named=True)
    )

    # Загрузила эталонные прогнозы следующей станции
    reference_predictions = (
        pl.scan_parquet(
            ROOT / "reports" / "predictions"
            / "station_test_predictions.parquet"
        )
        .sort("event_id")
        .head(check_size)
        .collect()
    )

    # Проверила соответствие эталонных наблюдений
    key_columns = [
        "user_id",
        "start_time",
        "station_id",
        "next_station_id"
    ]

    rows_match = (
        test_data.select(key_columns)
        .equals(
            reference_predictions.select(key_columns)
        )
    )

    # Определила ожидаемую структуру результата
    expected_columns = [
        "event_id",
        "station_id",
        "predicted_duration_sec",
        "predicted_duration_min",
        "pred_station",
        "top3_stations",
        "predicted_station_change"
    ]

    # Получила числовые прогнозы
    duration_sec = (
        predictions["predicted_duration_sec"]
        .to_numpy()
    )

    duration_min = (
        predictions["predicted_duration_min"]
        .to_numpy()
    )

    # Проверила корректность определения смены станции
    change_flags = (
        predictions["station_id"]
        != predictions["pred_station"]
    ).to_list()

    # Проверила обработку отсутствующих признаков
    missing_feature_check = False

    try:
        predictor.predict(
            input_data.drop(
                predictor.feature_columns[0]
            )
        )

    except ValueError:
        missing_feature_check = True

    # Проверила работу с пустой выборкой
    empty_predictions = predictor.predict(
        input_data.head(0)
    )

    # Проверила совместную работу моделей
    checks = {
        "Количество входных признаков": (
            input_data.width == 50
        ),

        "Целевые переменные отсутствуют": (
            "duration_sec" not in input_data.columns
            and "next_station_id" not in input_data.columns
        ),

        "Количество прогнозов корректно": (
            predictions.height == check_size
        ),

        "Структура результата корректна": (
            predictions.columns == expected_columns
        ),

        "Идентификаторы событий уникальны": (
            predictions["event_id"].n_unique()
            == check_size
        ),

        "Порядок наблюдений сохранен": (
            predictions["event_id"].to_list()
            == list(range(check_size))
        ),

        "Прогнозы длительности конечны": (
            np.isfinite(duration_sec).all()
        ),

        "Прогнозы длительности неотрицательны": (
            (duration_sec >= 0).all()
        ),

        "Перевод длительности в минуты корректен": (
            np.allclose(duration_sec / 60, duration_min)
        ),

        "Регрессия совпадает с отдельной моделью": (
            np.allclose(
                duration_sec,
                duration_predictions,
                atol=0.01,
                rtol=0
            )
        ),

        "Классификация совпадает с отдельной моделью": (
            predictions["pred_station"].to_list()
            == station_predictions["pred_station"].to_list()
        ),

        "Top-3 совпадает с отдельной моделью": (
            predictions["top3_stations"].to_list()
            == station_predictions["top3_stations"].to_list()
        ),

        "Тестовые наблюдения совпадают": (
            rows_match
        ),

        "Основные прогнозы совпадают с ноутбуком": (
            rows_match
            and predictions["pred_station"].to_list()
            == reference_predictions["pred_station"].to_list()
        ),

        "Top-3 совпадает с ноутбуком": (
            rows_match
            and predictions["top3_stations"].to_list()
            == reference_predictions["top3_stations"].to_list()
        ),

        "Признак смены станции рассчитан корректно": (
            predictions["predicted_station_change"].to_list()
            == change_flags
        ),

        "Одиночный прогноз длительности совпадает": (
            np.isclose(
                single_prediction["predicted_duration_sec"],
                duration_sec[0],
                atol=0.01,
                rtol=0
            )
        ),

        "Одиночный прогноз станции совпадает": (
            single_prediction["predicted_station"]
            == predictions["pred_station"][0]
        ),

        "Одиночный Top-3 совпадает": (
            single_prediction["top3_stations"]
            == predictions["top3_stations"].to_list()[0]
        ),

        "Отсутствующие признаки обрабатываются": (
            missing_feature_check
        ),

        "Пустая выборка обрабатывается": (
            empty_predictions.height == 0
            and empty_predictions.columns == expected_columns
        )
    }

    # Вывела результаты проверок
    print("\nРезультаты интеграционного тестирования:")

    for name, passed in checks.items():
        status = "OK" if passed else "ERROR"
        print(f"{status} | {name}")

    print("\nПример одиночного прогноза:")

    for key, value in single_prediction.items():
        print(f"{key}: {value}")

    print("\nПримеры совместных прогнозов:")
    print(predictions.head(5))

    # Рассчитала скорость прогнозирования
    print("\nПроизводительность:")
    print("Количество наблюдений:", check_size)
    print(f"Время прогнозирования: {prediction_time:.3f} сек")
    print(
        f"Наблюдений в секунду: "
        f"{check_size / prediction_time:.2f}"
    )

    # Вывела итоговую статистику
    print()
    print("Всего проверок:", len(checks))
    print("Успешных проверок:", sum(checks.values()))
    print("Все проверки пройдены:", all(checks.values()))

    assert all(checks.values()), "Не все проверки пройдены"


if __name__ == "__main__":
    main()