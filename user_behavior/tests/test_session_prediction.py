import sys
from pathlib import Path

import numpy as np
import polars as pl


# Подключила корневую папку проекта
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.session_prediction import SessionDurationPredictor


def main():

    # Загрузила готовую модель
    predictor = SessionDurationPredictor()

    print("Информация о модели:")

    for key, value in predictor.get_model_info().items():
        print(f"{key}: {value}")

    # Загрузила тестовые наблюдения
    test_data = (
        pl.scan_parquet(
            ROOT / "data" / "processed"
            / "session_duration_dataset.parquet"
        )
        .filter(pl.col("split") == "test")
        .head(1000)
        .collect()
    )

    # Оставила только входные признаки
    input_data = test_data.select(
        predictor.feature_columns
    )

    # Проверила пакетное прогнозирование
    predictions = predictor.predict(input_data)

    # Проверила прогнозирование в минутах
    predictions_min = predictor.predict_minutes(input_data)

    # Проверила одиночное прогнозирование
    single_prediction = predictor.predict_one(
        input_data.row(0, named=True)
    )

    # Загрузила сохраненные прогнозы из ноутбука
    saved_predictions = (
        pl.scan_parquet(
            ROOT / "reports" / "predictions"
            / "duration_test_predictions.parquet"
        )
        .head(1000)
        .collect()
    )

    # Определила столбцы для сопоставления наблюдений
    key_columns = [
        "user_id",
        "station_id",
        "start_time",
        "duration_sec"
    ]

    # Проверила соответствие тестовых наблюдений
    rows_match = (
        test_data.select(key_columns)
        .equals(saved_predictions.select(key_columns))
    )

    # Получила эталонные прогнозы
    reference_predictions = (
        saved_predictions["predicted_duration_sec"]
        .to_numpy()
    )

    # Сравнила прогнозы модуля и ноутбука
    if rows_match and len(predictions) == len(reference_predictions):

        max_difference = float(
            np.max(
                np.abs(predictions - reference_predictions)
            )
        )

        predictions_match = np.allclose(
            predictions,
            reference_predictions,
            atol=0.01,
            rtol=0
        )

    else:

        max_difference = None
        predictions_match = False

    # Проверила корректность результатов
    checks = {
        "Количество входных признаков": (
            input_data.width == 50
        ),
        "Целевая переменная отсутствует": (
            "duration_sec" not in input_data.columns
        ),
        "Количество прогнозов": (
            len(predictions) == 1000
        ),
        "Прогнозы конечны": (
            np.isfinite(predictions).all()
        ),
        "Прогнозы неотрицательны": (
            (predictions >= 0).all()
        ),
        "Перевод в минуты корректен": (
            np.allclose(
                predictions / 60,
                predictions_min
            )
        ),
        "Одиночный прогноз совпадает с пакетным": (
            np.isclose(
                single_prediction["predicted_duration_sec"],
                predictions[0],
                atol=0.01,
                rtol=0
            )
        ),
        "Количество эталонных прогнозов": (
            len(reference_predictions) == 1000
        ),
        "Тестовые наблюдения совпадают": (
            rows_match
        ),
        "Прогнозы модуля и ноутбука совпадают": (
            predictions_match
        )
    }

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
    print("Проверка воспроизводимости:")
    print("Количество наблюдений:", len(reference_predictions))
    print("Тестовые наблюдения совпадают:", rows_match)

    if max_difference is not None:
        print(f"Максимальная разница: {max_difference:.10f}")
    else:
        print("Максимальная разница: не рассчитана")

    print("Прогнозы совпадают:", predictions_match)

    # Вывела итоговую статистику
    print()
    print("Всего проверок:", len(checks))
    print("Успешных проверок:", sum(checks.values()))
    print("Все проверки пройдены:", all(checks.values()))

    assert all(checks.values()), "Не все проверки пройдены"


if __name__ == "__main__":
    main()