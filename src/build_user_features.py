
import json
from pathlib import Path

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "user_clustering"


def build_user_features():
    print("1. Загрузка данных...")

    sessions = pl.scan_parquet(
        DATA_DIR / "sessions_clean.parquet"
    ).select(
        "user_id",
        "start_time",
        "end_time",
        "duration_min",
        "latitude",
        "longitude",
        "has_coordinates",
    )

    stations = pl.read_parquet(
        DATA_DIR / "station_mapping.parquet"
    ).select(
        "station_id",
        "latitude",
        "longitude",
    )

    source_rows = sessions.select(
        pl.len()
    ).collect().item()

    source_users = sessions.select(
        pl.col("user_id").drop_nulls().n_unique()
    ).collect().item()

    print(f"Исходных сессий: {source_rows:,}")
    print(f"Исходных пользователей: {source_users:,}")
    print(f"Станций: {stations.height:,}")

    # Проверяем уникальность координат в справочнике
    coordinate_count = stations.select(
        pl.struct("latitude", "longitude").n_unique()
    ).item()

    if coordinate_count != stations.height:
        raise ValueError(
            "В справочнике обнаружены повторяющиеся координаты"
        )

    print("\n2. Проверка и подготовка сессий...")

    sessions = sessions.filter(
        pl.col("user_id").is_not_null()
        & pl.col("start_time").is_not_null()
        & pl.col("end_time").is_not_null()
        & pl.col("duration_min").is_finite()
        & (pl.col("duration_min") >= 0)
        & (pl.col("end_time") >= pl.col("start_time"))
    )

    # Присоединяем идентификаторы станций
    sessions = sessions.join(
        stations.lazy(),
        on=["latitude", "longitude"],
        how="left",
    ).with_columns(
        pl.when(pl.col("has_coordinates").fill_null(False))
        .then(pl.col("station_id"))
        .otherwise(None)
        .alias("station_id")
    )

    # Календарные признаки
    sessions = sessions.with_columns(
        pl.col("start_time").dt.date().alias("session_date"),
        pl.col("start_time").dt.hour().alias("hour"),
        pl.col("start_time").dt.weekday().alias("weekday"),
    ).with_columns(
        (
            (pl.col("hour") >= 23)
            | (pl.col("hour") < 6)
        ).alias("is_night"),
        (pl.col("weekday") >= 6).alias("is_weekend"),
    )

    print("\n3. Расчет переходов между станциями...")

    # Сортируем подключения каждого пользователя
    sessions = sessions.sort(
        ["user_id", "start_time", "end_time"]
    ).with_columns(
        pl.len().over(
            ["user_id", "start_time"]
        ).alias("same_start_count")
    )

    sessions = sessions.with_columns(
        pl.col("station_id").shift(1)
        .over("user_id").alias("prev_station"),

        pl.col("latitude").shift(1)
        .over("user_id").alias("prev_latitude"),

        pl.col("longitude").shift(1)
        .over("user_id").alias("prev_longitude"),

        pl.col("same_start_count").shift(1)
        .over("user_id").alias("prev_start_count"),

        pl.col("end_time").cum_max().shift(1)
        .over("user_id").alias("prev_max_end"),
    )

    # Сравниваем соседей по старту после окончания всех предыдущих сессий
    sessions = sessions.with_columns(
        (
            pl.col("station_id").is_not_null()
            & pl.col("prev_station").is_not_null()
            & (pl.col("same_start_count") == 1)
            & (pl.col("prev_start_count") == 1)
            & (
                pl.col("start_time")
                >= pl.col("prev_max_end")
            )
        ).fill_null(False).alias("valid_transition")
    )

    sessions = sessions.with_columns(
        pl.when(pl.col("valid_transition"))
        .then(
            pl.col("station_id") != pl.col("prev_station")
        )
        .otherwise(None)
        .alias("station_changed")
    )

    print("\n4. Расчет расстояний между станциями...")

    # Формула гаверсинусов
    lat1 = pl.col("prev_latitude").radians()
    lat2 = pl.col("latitude").radians()

    dlat = lat2 - lat1
    dlon = (
        pl.col("longitude") - pl.col("prev_longitude")
    ).radians()

    a = (
        (dlat / 2).sin().pow(2)
        + lat1.cos()
        * lat2.cos()
        * (dlon / 2).sin().pow(2)
    )

    distance = (
        2 * 6371 * a.clip(0, 1).sqrt().arcsin()
    )

    sessions = sessions.with_columns(
        pl.when(pl.col("valid_transition"))
        .then(distance)
        .otherwise(None)
        .alias("transition_km")
    )

    print("\n5. Агрегация признаков по пользователям...")

    user_features = sessions.group_by("user_id").agg(
        pl.len().alias("session_count"),

        pl.col("session_date")
        .n_unique().alias("active_days"),

        pl.col("duration_min")
        .mean().alias("mean_duration_min"),

        pl.col("duration_min")
        .median().alias("median_duration_min"),

        pl.col("station_id")
        .drop_nulls().n_unique().alias("unique_stations"),

        pl.col("station_changed")
        .mean().alias("station_change_ratio"),

        pl.col("transition_km")
        .mean().alias("mean_transition_km"),

        pl.col("is_night")
        .mean().alias("night_session_ratio"),

        pl.col("is_weekend")
        .mean().alias("weekend_session_ratio"),

        pl.col("valid_transition")
        .sum().alias("valid_transitions"),

        pl.col("station_id")
        .is_not_null().mean().alias("station_match_ratio"),
    ).with_columns(
        (
            pl.col("session_count")
            / pl.col("active_days")
        ).alias("sessions_per_active_day")
    ).sort("user_id").collect()

    feature_columns = [
        "active_days",
        "sessions_per_active_day",
        "mean_duration_min",
        "median_duration_min",
        "unique_stations",
        "station_change_ratio",
        "mean_transition_km",
        "night_session_ratio",
        "weekend_session_ratio",
    ]

    print("\n6. Проверка итоговой таблицы...")

    assert user_features.height > 0
    assert (
        user_features["user_id"].n_unique()
        == user_features.height
    )

    null_counts = dict(zip(
        feature_columns,
        user_features.select(
            feature_columns
        ).null_count().row(0),
    ))

    quality = {
        "source_sessions": source_rows,
        "used_sessions": int(
            user_features["session_count"].sum()
        ),
        "source_users": source_users,
        "users": user_features.height,
        "clustering_features": feature_columns,
        "null_counts": null_counts,
        "users_without_valid_transitions": (
            user_features.filter(
                pl.col("valid_transitions") == 0
            ).height
        ),
        "users_without_known_stations": (
            user_features.filter(
                pl.col("unique_stations") == 0
            ).height
        ),
        "station_match_ratio": float(
            (
                user_features["station_match_ratio"]
                * user_features["session_count"]
            ).sum()
            / user_features["session_count"].sum()
        ),
    }

    print(f"Размер таблицы: {user_features.shape}")

    print("\nПропуски в признаках:")
    for name, count in null_counts.items():
        print(f"  {name}: {count}")

    print("\nОписательная статистика:")

    with pl.Config(tbl_cols=-1, tbl_width_chars=180):
        print(
            user_features.select(feature_columns)
            .describe()
        )

    print("\n7. Сохранение результатов...")

    user_features.write_parquet(
        DATA_DIR / "user_features.parquet"
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with open(
        REPORT_DIR / "clustering_feature_quality.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            quality,
            file,
            ensure_ascii=False,
            indent=4,
        )

    print("\nОтчет о качестве:")
    print(json.dumps(
        quality, ensure_ascii=False, indent=4
    ))

    print("\nГотово!")
    print("Сохранено: user_features.parquet")
    print(f"Сохранено: {REPORT_DIR.relative_to(ROOT) / 'clustering_feature_quality.json'}")


if __name__ == "__main__":
    build_user_features()
