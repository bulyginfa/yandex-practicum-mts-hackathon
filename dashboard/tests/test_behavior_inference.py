import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import polars as pl
import streamlit as st
from streamlit.testing.v1 import AppTest


ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = ROOT.parent
PAGE = ROOT / "pages" / "1_behavior.py"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from user_behavior.src.user_behavior_predictor import UserBehaviorPredictor


class BehaviorInferenceTests(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Загрузила обученные модели из командного репозитория
        cls.predictor = UserBehaviorPredictor(
            duration_model_dir=PROJECT_ROOT / "user_behavior/models/duration",
            station_model_dir=PROJECT_ROOT / "user_behavior/models/next_station",
            processed_dir=PROJECT_ROOT / "user_behavior/data/processed"
        )

        stations = cls.predictor.station_predictor.station_mapping.sort("station_id")
        cls.data = cls.make_observations(stations.head(3))
        cls.expected = cls.predictor.predict(cls.data)

        # У нового пользователя на станции №45 два кандидата, на №200 — один.
        cls.short_lists = cls.make_observations(
            stations.filter(pl.col("station_id").is_in([45, 200]))
        )

    @classmethod
    def make_observations(cls, stations):
        # Сформировала синтетические наблюдения
        rows = []

        for i, station in enumerate(stations.iter_rows(named=True)):

            station_id = station["station_id"]
            latitude = station["latitude"]
            longitude = station["longitude"]

            row = {
                "user_id": f"synthetic_user_{i}",
                "station_id": station_id,
                "hour": 12,
                "minute": 0,
                "day_of_week": 2,
                "day_of_month": 1,
                "month": 10,
                "is_weekend": False,
                "minute_of_day": 720,
                "time_sin": 0.0,
                "time_cos": -1.0,
                "weekday_sin": float(np.sin(4 * np.pi / 7)),
                "weekday_cos": float(np.cos(4 * np.pi / 7)),
                "user_history_count": 5,
                "user_history_days": 3,
                "station_lag_1": station_id,
                "station_lag_2": station_id,
                "station_lag_3": station_id,
                "station_lag_5": station_id,
                "time_since_prev_event_sec": 1800,
                "same_as_previous_station": True,
                "is_first_event": False,
                "station_visit_count": 5,
                "station_visit_ratio": 1.0,
                "time_since_station_visit_sec": 1800,
                "is_new_station_for_user": False,
                "user_unique_stations": 1,
                "user_station_changes": 0,
                "user_known_transitions": 4,
                "user_station_change_ratio": 0.0,
                "latitude": latitude,
                "longitude": longitude,
                "prev_latitude": latitude,
                "prev_longitude": longitude,
                "prev_distance_km": 0.0,
                "prev_speed_kmh": 0.0,
                "prev_distance_log": 0.0,
                "prev_speed_log": 0.0,
                "time_since_prev_event_log": float(np.log1p(1800)),
                "is_long_distance_transition": False,
                "is_unusual_speed": False,
                "is_extreme_speed": False,
                "completed_session_count": 5,
                "historical_duration_mean": 600.0,
                "historical_duration_min": 300,
                "historical_duration_max": 900,
                "historical_duration_range": 600,
                "historical_duration_mean_log": float(np.log1p(600)),
                "time_since_last_completion_sec": 1200,
                "has_completed_history": True
            }

            rows.append(row)

        # Привела признаки к формату обучающих данных
        return pl.DataFrame(rows).with_columns(
            pl.col(
                "station_id",
                "station_lag_1",
                "station_lag_2",
                "station_lag_3",
                "station_lag_5",
                "user_history_count",
                "station_visit_count",
                "user_unique_stations",
                "user_station_changes",
                "user_known_transitions",
                "completed_session_count"
            ).cast(pl.UInt32),

            pl.col(
                "hour",
                "minute",
                "day_of_week",
                "day_of_month",
                "month"
            ).cast(pl.Int8),

            pl.col("minute_of_day").cast(pl.Int16),

            pl.col(
                "time_sin",
                "time_cos",
                "weekday_sin",
                "weekday_cos",
                "station_visit_ratio",
                "user_station_change_ratio",
                "prev_distance_km",
                "prev_speed_kmh",
                "prev_distance_log",
                "prev_speed_log",
                "time_since_prev_event_log",
                "historical_duration_mean",
                "historical_duration_mean_log"
            ).cast(pl.Float32)
        ).select(cls.predictor.feature_columns)

    @staticmethod
    def parquet_bytes(data):
        buffer = io.BytesIO()
        data.write_parquet(buffer)
        return buffer.getvalue()

    def page(self):
        app = AppTest.from_file(
            str(PAGE),
            default_timeout=60
        ).run()

        self.assertFalse(app.exception)
        self.assertFalse(app.error)

        return app

    def upload(self, app, data):
        app.file_uploader[0].upload(
            "synthetic_behavior.parquet",
            self.parquet_bytes(data)
        ).run()

        self.assertFalse(app.exception)
        self.assertFalse(app.error)

        return app

    def assert_predictions_equal(self, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.schema, expected.schema)

        for column in expected.columns:

            with self.subTest(column=column):

                if expected.schema[column] in (pl.Float32, pl.Float64):

                    np.testing.assert_allclose(
                        actual[column].to_numpy(),
                        expected[column].to_numpy(),
                        atol=1e-8,
                        rtol=0
                    )

                else:

                    self.assertTrue(
                        actual[column].equals(expected[column])
                    )

    def assert_no_prediction(self, app):
        self.assertFalse(app.exception)
        self.assertNotIn("behavior_result", app.session_state)

        self.assertFalse(
            any(
                item.value == "Результат прогнозирования"
                for item in app.subheader
            )
        )

        self.assertFalse(app.get("download_button"))

    def test_single_prediction(self):
        # Проверила прогноз для выбранного наблюдения
        app = self.upload(self.page(), self.data)

        app.number_input(
            key="behavior_observation"
        ).set_value(2).run()

        app.button(key="behavior_predict").click().run()

        self.assertFalse(app.exception)
        self.assertFalse(app.error)

        actual = app.session_state["behavior_result"]["predictions"]
        expected = self.predictor.predict(self.data.slice(1, 1))

        self.assert_predictions_equal(actual, expected)

        metrics = {
            metric.label: metric.value
            for metric in app.metric
        }

        self.assertEqual(
            metrics["Текущая станция"],
            str(expected["station_id"][0])
        )

        self.assertEqual(
            metrics["Следующая станция"],
            str(expected["pred_station"][0])
        )

        self.assertEqual(
            app.dataframe[-1].value["ID станции"].tolist(),
            expected["top3_stations"].to_list()[0]
        )

        self.assertTrue(app.get("download_button"))

    def test_batch_prediction(self):
        # Проверила пакетное прогнозирование
        app = self.upload(self.page(), self.data)

        app.radio(
            key="behavior_prediction_mode"
        ).set_value("Все наблюдения").run()

        app.button(key="behavior_predict").click().run()

        self.assertFalse(app.exception)
        self.assertFalse(app.error)

        actual = app.session_state["behavior_result"]["predictions"]

        self.assert_predictions_equal(actual, self.expected)

        self.assertEqual(
            len(app.dataframe[-1].value),
            self.data.height
        )

        self.assertTrue(app.get("download_button"))

    def test_invalid_user_id_blocks_upload_and_clears_result(self):
        # Вторая строка должна проверяться, даже если выбрана только первая.
        for ids in (["u", None], ["u", ""], ["u", " \t\n"], [1.0, np.nan], [1.0, np.inf]):
            with self.subTest(ids=ids):
                app = self.upload(self.page(), self.data)
                app.button(key="behavior_predict").click().run()
                self.assertIn("behavior_result", app.session_state)

                invalid = self.data.head(2).with_columns(pl.Series("user_id", ids))
                app.file_uploader[0].upload(
                    "invalid.parquet", self.parquet_bytes(invalid)
                ).run()

                self.assertTrue(app.error)
                self.assertIn("user_id", app.error[0].value)
                self.assertFalse(any(button.key == "behavior_predict" for button in app.button))
                self.assert_no_prediction(app)

    def test_station_predictor_rejects_invalid_user_id(self):
        for user_id in (None, "", "   ", np.nan, -np.inf):
            with self.subTest(user_id=user_id):
                data = self.data.head(1).with_columns(pl.lit(user_id).alias("user_id"))
                with self.assertRaisesRegex(ValueError, "user_id"):
                    self.predictor.predict_next_station(data)

    def test_numeric_zero_and_leading_zeros_are_valid_user_ids(self):
        for user_id in (0, "001"):
            with self.subTest(user_id=user_id):
                data = self.data.head(1).with_columns(pl.lit(user_id).alias("user_id"))
                prepared = self.predictor.station_predictor.prepare_input(data)
                self.assertEqual(prepared["user_id"][0], str(user_id))
                app = self.upload(self.page(), data)
                app.button(key="behavior_predict").click().run()
                self.assertFalse(app.error)
                self.assertTrue(app.get("download_button"))

    def test_single_prediction_shows_actual_candidate_count(self):
        for index, candidates in enumerate(([45, 2483], [200])):
            with self.subTest(candidates=candidates):
                data = self.short_lists.slice(index, 1)
                app = self.upload(self.page(), data)
                app.button(key="behavior_predict").click().run()
                self.assertFalse(app.exception)
                self.assertFalse(app.error)
                shown = app.dataframe[-1].value["ID станции"].tolist()
                expected = self.predictor.predict_next_station(data)
                self.assertCountEqual(shown, candidates)
                self.assertEqual(shown, expected["top3_stations"].to_list()[0])
                self.assertIn(f"({len(candidates)})", app.subheader[-1].value)

    def test_batch_keeps_short_candidate_lists_in_export(self):
        app = self.upload(self.page(), self.short_lists)
        app.radio(key="behavior_prediction_mode").set_value("Все наблюдения").run()
        # Читаем именно те байты, которые получает кнопка скачивания.
        with patch.object(st, "download_button", wraps=st.download_button) as download:
            app.button(key="behavior_predict").click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        exported = pl.read_parquet(io.BytesIO(download.call_args.kwargs["data"]))
        self.assertEqual(exported["top3_stations"].list.len().to_list(), [2, 1])
        self.assert_predictions_equal(exported, self.predictor.predict(self.short_lists))
        columns = json.loads(app.dataframe[-1].proto.columns)
        self.assertIn("до 3", columns["top3_stations"]["label"])

    def test_missing_features(self):
        # Проверила отсутствие обязательного признака
        app = self.page()

        incomplete = self.data.drop("user_id")

        app.file_uploader[0].upload(
            "incomplete.parquet",
            self.parquet_bytes(incomplete)
        ).run()

        self.assertFalse(app.exception)
        self.assertTrue(app.error)
        self.assertIn("user_id", app.error[0].value)

        self.assert_no_prediction(app)

    def test_corrupted_parquet(self):
        # Проверила обработку поврежденного файла
        app = self.page()

        app.file_uploader[0].upload(
            "corrupted.parquet",
            b"not a parquet file"
        ).run()

        self.assertFalse(app.exception)
        self.assertTrue(app.error)

        self.assert_no_prediction(app)

    def test_null_station(self):
        # Проверила наблюдение без известной текущей станции
        app = self.page()

        invalid = self.data.with_columns(
            pl.lit(None, dtype=pl.UInt32).alias("station_id")
        )

        app.file_uploader[0].upload(
            "null_station.parquet",
            self.parquet_bytes(invalid)
        ).run()

        self.assertFalse(app.exception)
        self.assertTrue(app.error)

        self.assert_no_prediction(app)

    def test_mode_change_clears_predictions(self):
        # Проверила очистку результатов при смене режима
        app = self.upload(self.page(), self.data)

        app.button(key="behavior_predict").click().run()

        self.assertIn("behavior_result", app.session_state)

        app.radio(
            key="behavior_prediction_mode"
        ).set_value("Все наблюдения").run()

        self.assert_no_prediction(app)

    def test_observation_change_clears_predictions(self):
        # Проверила очистку результатов при смене наблюдения
        app = self.upload(self.page(), self.data)

        app.button(key="behavior_predict").click().run()

        self.assertIn("behavior_result", app.session_state)

        app.number_input(
            key="behavior_observation"
        ).set_value(2).run()

        self.assert_no_prediction(app)

    def test_invalid_upload_clears_predictions(self):
        # Проверила очистку результатов при загрузке другого файла
        app = self.upload(self.page(), self.data)

        app.button(key="behavior_predict").click().run()

        self.assertIn("behavior_result", app.session_state)

        app.file_uploader[0].upload(
            "invalid.parquet",
            self.parquet_bytes(self.data.drop("user_id"))
        ).run()

        self.assertTrue(app.error)

        self.assert_no_prediction(app)


if __name__ == "__main__":
    unittest.main()
