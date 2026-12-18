import sys
from pathlib import Path

import pandas as pd
import polars as pl


# Подключила корневую папку проекта
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.next_station import NextStationPredictor


def check_station_ids(predictor):
    # У нового абонента нет истории. Неизвестный лаг не должен попасть в Top-3
    row = dict.fromkeys(predictor.feature_columns)
    row.update(user_id="unknown", station_id=452, station_lag_1=None)
    known = set(predictor.station_mapping["station_id"].to_list())
    checks = {}
    for method in ("predict_one", "predict"):
        def predict(values):
            if method == "predict_one":
                return predictor.predict_one(values)["top3_stations"]
            return predictor.predict(pl.DataFrame([values]))["top3_stations"].to_list()[0]

        candidates = predict(row)
        checks[f"{method}, пустой лаг"] = (
            1 <= len(candidates) <= 3
            and len(candidates) == len(set(candidates))
            and set(candidates) <= known
        )
        for field in ["station_id", *(f"station_lag_{i}" for i in predictor.recent_lags)]:
            for value in (3043, 452.9):
                name = f"{method}, отклонено {field}={value}"
                try:
                    predict({**row, field: value})
                except ValueError as error:
                    checks[name] = field in str(error)
                else:
                    checks[name] = False
    # В pandas столбцы из одних None не имеют числового типа
    frame = pd.DataFrame([row])
    expected = predictor.predict_one(row)["top3_stations"]
    checks["predict_one, пустые координаты и история в pandas"] = (
        predictor.predict_one(frame)["top3_stations"] == expected
    )
    checks["predict, пустые координаты и история в pandas"] = (
        predictor.predict(frame)["top3_stations"].to_list() == [expected]
    )
    return checks


def main():

    # Загрузила готовую модель
    predictor = NextStationPredictor()

    print("Информация о модели:")

    for key, value in predictor.get_model_info().items():
        print(f"{key}: {value}")

    # Определила размер проверочной выборки
    check_size = 1000

    # Загрузила тестовые наблюдения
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

    # Получила пакетные прогнозы
    predictions = predictor.predict(input_data)

    # Получила одиночный прогноз
    single_prediction = predictor.predict_one(
        input_data.row(0, named=True)
    )

    # Загрузила сохраненные прогнозы ноутбука
    saved_predictions = (
        pl.scan_parquet(
            ROOT / "reports" / "predictions"
            / "station_test_predictions.parquet"
        )
        .sort("event_id")
        .head(check_size)
        .collect()
    )

    # Проверила соответствие тестовых наблюдений
    key_columns = [
        "user_id",
        "start_time",
        "station_id",
        "next_station_id"
    ]

    rows_match = (
        test_data.select(key_columns)
        .equals(
            saved_predictions.select(key_columns)
        )
    )

    # Сравнила прогнозы модели с результатами ноутбука
    reference_match = (
        predictions["pred_station"].to_list()
        == saved_predictions["pred_station"].to_list()
    )

    top3_match = (
        predictions["top3_stations"].to_list()
        == saved_predictions["top3_stations"].to_list()
    )

    # Получила список известных станций
    known_stations = set(
        predictor.station_mapping["station_id"].to_list()
    )

    predicted_stations = (
        predictions["pred_station"].to_list()
    )

    top3_lists = (
        predictions["top3_stations"].to_list()
    )

    # Проверила корректность итоговых прогнозов
    checks = {
        "Количество входных признаков": (
            input_data.width == 50
        ),

        "Целевая переменная отсутствует": (
            "next_station_id" not in input_data.columns
        ),

        "Количество признаков ранжирования": (
            len(predictor.ranking_features) == 71
        ),

        "Количество прогнозов": (
            predictions.height == check_size
        ),

        "Идентификаторы событий уникальны": (
            predictions["event_id"].n_unique()
            == check_size
        ),

        "Исходный порядок событий сохранен": (
            predictions["event_id"].to_list()
            == list(range(check_size))
        ),

        "Нет пропусков в прогнозах": (
            predictions["pred_station"].null_count() == 0
        ),

        "Все прогнозируемые станции известны": (
            all(
                station in known_stations
                for station in predicted_stations
            )
        ),

        "Все кандидаты принадлежат справочнику": (
            all(
                station in known_stations
                for candidates in top3_lists
                for station in candidates
            )
        ),

        "Количество кандидатов корректно": (
            all(
                1 <= len(candidates) <= predictor.top_k
                for candidates in top3_lists
            )
        ),

        "В списках кандидатов нет дубликатов": (
            all(
                len(candidates) == len(set(candidates))
                for candidates in top3_lists
            )
        ),

        "Первый кандидат совпадает с основным прогнозом": (
            all(
                station == candidates[0]
                for station, candidates in zip(
                    predicted_stations,
                    top3_lists
                )
            )
        ),

        "Одиночный прогноз совпадает с пакетным": (
            single_prediction["predicted_station"]
            == predicted_stations[0]
        ),

        "Одиночный Top-3 совпадает с пакетным": (
            single_prediction["top3_stations"]
            == top3_lists[0]
        ),

        "Количество эталонных прогнозов": (
            saved_predictions.height == check_size
        ),

        "Тестовые наблюдения совпадают": (
            rows_match
        ),

        "Прогнозы модуля и ноутбука совпадают": (
            rows_match and reference_match
        ),

        "Top-3 модуля и ноутбука совпадают": (
            rows_match and top3_match
        )
    }

    checks.update(check_station_ids(predictor))

    # Вывела результаты проверок
    print()
    print("Результаты проверок:")

    for name, passed in checks.items():
        status = "OK" if passed else "ERROR"
        print(f"{status} | {name}")

    print()
    print("Пример одиночного прогноза:")
    print(single_prediction)

    print()
    print("Примеры пакетных прогнозов:")
    print(predictions.head(5))

    # Рассчитала долю совпадающих прогнозов
    if rows_match and predictions.height == saved_predictions.height:

        exact_match_percent = (
            sum(
                current == reference
                for current, reference in zip(
                    predicted_stations,
                    saved_predictions["pred_station"].to_list()
                )
            )
            / check_size * 100
        )

        top3_match_percent = (
            sum(
                current == reference
                for current, reference in zip(
                    top3_lists,
                    saved_predictions["top3_stations"].to_list()
                )
            )
            / check_size * 100
        )

        print()
        print("Проверка воспроизводимости:")

        print(
            f"Совпадение основных прогнозов: "
            f"{exact_match_percent:.4f}%"
        )

        print(
            f"Совпадение Top-3: "
            f"{top3_match_percent:.4f}%"
        )

    # Вывела итоговую статистику
    print()
    print("Всего проверок:", len(checks))
    print("Успешных проверок:", sum(checks.values()))
    print("Все проверки пройдены:", all(checks.values()))

    assert all(checks.values()), "Не все проверки пройдены"


if __name__ == "__main__":
    main()