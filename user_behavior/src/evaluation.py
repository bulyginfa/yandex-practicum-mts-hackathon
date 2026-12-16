"""Сверка итоговых метрик и подготовка примеров для дашборда."""

import json
import math
from pathlib import Path
from shutil import copyfile

import polars as pl


SUMMARY = "user_behavior_final_summary.json"


def verify_reports(reports: Path):
    """Пересчитать метрики из полных прогнозов независимо от расчётов 08."""
    summary = json.loads((reports / SUMMARY).read_text(encoding="utf-8"))
    duration = summary["duration"]
    station = summary["next_station"]
    predictions = reports / "predictions"
    error = pl.col("predicted_duration_sec") - pl.col("duration_sec")
    count, mae, rmse, bias = (
        pl.scan_parquet(predictions / "duration_test_predictions.parquet")
        .select(pl.len(), error.abs().mean().alias("mae"),
                (error * error).mean().sqrt().alias("rmse"), error.mean().alias("bias"))
        .collect().row(0)
    )
    target = pl.col("next_station_id")
    top1 = pl.col("pred_station") == target
    top3 = pl.col("top3_stations").list.contains(target)
    change = pl.col("station_id") != target
    size, accuracy, accuracy3, change1, change3 = (
        pl.scan_parquet(predictions / "station_test_predictions.parquet")
        .select(pl.len(), top1.mean(), top3.mean(),
                top1.filter(change).mean().alias("change1"),
                top3.filter(change).mean().alias("change3"))
        .collect().row(0)
    )

    def compare(name, expected, actual):
        if not math.isclose(expected, actual, rel_tol=1e-10, abs_tol=1e-10):
            raise ValueError(f"{name}: ожидается {expected}, в отчёте {actual}")

    def model_row(filename, model, transition=False):
        rows = pl.read_csv(reports / filename).filter(pl.col("model") == model)
        if transition:
            rows = rows.filter(pl.col("transition_type") == "Station Change")
        return rows.row(by_predicate=pl.col("model") == model, named=True)

    d = model_row("duration_final_metrics.csv", duration["model"])
    s = model_row("station_final_metrics.csv", station["model"])
    changes = model_row("station_final_transition_metrics.csv", station["model"], True)
    compare("duration.test_samples", count, duration["test_samples"])
    compare("samples", count, d["samples"])
    compare("next_station.test_samples", size, station["test_samples"])
    for key, value in [("MAE", mae), ("RMSE", rmse), ("Bias", bias)]:
        compare(key, value, d[key])
        compare(key, round(value, 4), duration[key + "_sec"])
    compare("MAE_min", round(mae / 60, 4), duration["MAE_min"])
    compare("MAE_min_test", mae / 60, d["MAE_min_test"])
    for key, value, changed in [("Accuracy", accuracy, change1),
                                ("Top3_Accuracy", accuracy3, change3)]:
        compare(key, value, s[key + "_test"])
        compare(key, round(value, 4), station[key])
        compare("Change_" + key, changed, changes[key + "_test"])
        compare("Change_" + key, round(changed, 4), station["Change_" + key])


def export_dashboard(reports: Path, destination: Path):
    """Сохранить сводку и по 100 строк из каждого файла текущего запуска."""
    (destination / "predictions").mkdir(parents=True, exist_ok=True)
    for name in ("duration", "station"):
        path = Path("predictions") / f"{name}_test_predictions.parquet"
        pl.read_parquet(reports / path, n_rows=100).write_parquet(destination / path)
    copyfile(reports / SUMMARY, destination / SUMMARY)
