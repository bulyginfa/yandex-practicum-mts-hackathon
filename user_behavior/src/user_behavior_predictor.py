import polars as pl
import pandas as pd

from .session_prediction import SessionDurationPredictor
from .next_station import NextStationPredictor


class UserBehaviorPredictor:
    """Единый интерфейс прогнозирования пользовательского поведения"""

    def __init__(
        self,
        duration_model_dir=None,
        station_model_dir=None,
        processed_dir=None
    ):

        # Подключила модель длительности сессии
        self.duration_predictor = SessionDurationPredictor(
            model_dir=duration_model_dir,
            processed_dir=processed_dir
        )

        # Подключила модель следующей станции
        self.station_predictor = NextStationPredictor(
            model_dir=station_model_dir,
            processed_dir=processed_dir
        )

        # Объединила обязательные входные признаки
        self.feature_columns = list(
            dict.fromkeys(
                self.duration_predictor.feature_columns
                + self.station_predictor.feature_columns
            )
        )

    def predict_duration(self, data):
        """Прогнозирование длительности сессий в секундах"""

        return self.duration_predictor.predict(data)

    def predict_next_station(self, data):
        """Прогнозирование следующей станции"""

        return self.station_predictor.predict(data)

    def predict(self, data):
        """Совместное пакетное прогнозирование"""

        # Привела входные данные к единому формату
        if isinstance(data, dict):
            data = pl.DataFrame([data])

        elif isinstance(data, pd.DataFrame):
            data = pl.from_pandas(data)

        elif not isinstance(data, pl.DataFrame):
            raise TypeError(
                "Ожидается dict, pandas.DataFrame или polars.DataFrame"
            )

        # Проверила наличие обязательных признаков
        missing_features = (
            set(self.feature_columns) - set(data.columns)
        )

        if missing_features:
            raise ValueError(
                f"Отсутствуют признаки: {sorted(missing_features)}"
            )

        # Получила прогнозы длительности
        duration_predictions = (
            self.duration_predictor.predict(data)
        )

        # Получила прогнозы следующей станции
        station_predictions = (
            self.station_predictor.predict(data)
        )

        # Проверила соответствие количества прогнозов
        if station_predictions.height != len(duration_predictions):
            raise RuntimeError(
                "Количество прогнозов двух моделей не совпадает"
            )

        # Объединила результаты обеих моделей
        results = (
            station_predictions
            .sort("event_id")
            .with_columns(
                pl.Series(
                    "predicted_duration_sec",
                    duration_predictions
                )
            )
            .with_columns(
                (
                    pl.col("predicted_duration_sec") / 60
                ).alias("predicted_duration_min"),

                (
                    pl.col("station_id")
                    != pl.col("pred_station")
                ).alias("predicted_station_change")
            )
            .select(
                "event_id",
                "station_id",
                "predicted_duration_sec",
                "predicted_duration_min",
                "pred_station",
                "top3_stations",
                "predicted_station_change"
            )
        )

        return results

    def predict_one(self, features):
        """Совместное прогнозирование для одного события"""

        # Получила прогноз длительности
        duration_result = (
            self.duration_predictor.predict_one(features)
        )

        # Получила прогноз следующей станции
        station_result = (
            self.station_predictor.predict_one(features)
        )

        # Объединила результаты
        return {
            **duration_result,
            **station_result
        }

    def get_model_info(self):
        """Получение информации об обеих моделях"""

        return {
            "duration_model": (
                self.duration_predictor.get_model_info()
            ),
            "station_model": (
                self.station_predictor.get_model_info()
            ),
            "required_feature_count": len(
                self.feature_columns
            )
        }