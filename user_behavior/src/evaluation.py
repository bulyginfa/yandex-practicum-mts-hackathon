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


def select_examples(frame: pl.DataFrame, task: str, n: int = 100) -> pl.DataFrame:
    """Сбалансировать иллюстрации, сохраняя порядок хеша и охват пользователей."""
    if task not in ("station", "duration") or n < 1:
        raise ValueError("Нужна задача station или duration и положительный размер")
    if len(frame) < n or frame["event_key"].n_unique() != len(frame) or frame["event_key"].null_count():
        raise ValueError(f"Для иллюстрации нужно не менее {n} событий с уникальными ключами")
    if task == "station":
        group = pl.col("station_id") != pl.col("next_station_id")
        target = n // 2
    else:
        group = pl.col("station_id").is_null()
        target = round(n / 10)
    ranked = frame.select("event_key", "user_id", group.alias("group")).with_columns(
        pl.col("event_key").hash(seed=42).alias("rank")
    ).sort("rank", "event_key")
    size = int(ranked["group"].sum())
    target = min(size, max(target, n - (len(frame) - size)))
    quota = {True: target, False: n - target}
    chosen, users = [], set()
    # Сначала берём пользователей, доступных только в одной группе.
    first = ranked.unique(["user_id", "group"], maintain_order=True)
    exclusive = first.filter(pl.len().over("user_id") == 1)
    for subset in (exclusive, first, ranked):
        for key, user, flag, _ in subset.iter_rows():
            if not quota[flag] or key in chosen or (subset is not ranked and user in users):
                continue
            chosen.append(key)
            users.add(user)
            quota[flag] -= 1
            if len(chosen) == n:
                return ranked.filter(pl.col("event_key").is_in(chosen)).select("event_key").join(
                    frame, on="event_key", validate="1:1", maintain_order="left"
                ).drop("event_key", "event_id", strict=False)
    raise ValueError("Невозможно заполнить иллюстративную выборку")


def verify_examples(reports: Path, destination: Path):
    """Сверить состав и порядок строк независимо от сжатия Parquet."""
    verify_reports(reports)
    if (reports / SUMMARY).read_bytes() != (destination / SUMMARY).read_bytes():
        raise ValueError("Выгрузка не соответствует сводке")
    for task in ("duration", "station"):
        path = Path("predictions") / f"{task}_test_predictions.parquet"
        expected = select_examples(pl.read_parquet(reports / path), task)
        if not expected.equals(pl.read_parquet(destination / path)):
            raise ValueError(f"{path}: не совпали 100 примеров")


def export_dashboard(reports: Path, destination: Path):
    """Отобрать примеры без повторного вызова моделей."""
    (destination / "predictions").mkdir(parents=True, exist_ok=True)
    for name in ("duration", "station"):
        path = Path("predictions") / f"{name}_test_predictions.parquet"
        select_examples(pl.read_parquet(reports / path), name).write_parquet(destination / path)
    copyfile(reports / SUMMARY, destination / SUMMARY)


def _predictions(task, model, data):
    """Связать локальную нумерацию пакета с ключом до объединения прогнозов."""
    frames = []
    for batch in data.iter_slices(20_000):
        inputs = batch.select(model.feature_columns)
        result = model.predict(inputs)
        keys = batch.select("event_key", "user_id", "station_id", "start_time")
        if task == "duration":
            frame = keys.with_columns(batch["duration_sec"], pl.Series("predicted_duration_sec", result))
        else:
            frame = keys.with_columns(batch["next_station_id"]).with_row_index("event_id").join(
                result, on=["event_id", "station_id"], how="inner", validate="1:1", maintain_order="left"
            ).drop("event_id")
        if not frame["event_key"].equals(batch["event_key"]):
            raise ValueError("Разные события у входа и результата")
        frames.append(frame)
    rows = pl.concat(frames)
    if task == "station":
        rows = rows.with_row_index("event_id").with_columns(pl.col("event_id").cast(pl.UInt64))
    return rows


def _metrics(task, rows, model, source):
    import numpy as np

    if task == "duration":
        error = rows["predicted_duration_sec"].to_numpy() - rows["duration_sec"].to_numpy()
        if not np.isfinite(error).all() or rows["predicted_duration_sec"].min() < 0:
            raise ValueError("Некорректная длительность")
        return dict(mae=float(np.abs(error).mean()), rmse=float(np.sqrt((error**2).mean())),
                    bias=float(error.mean()), samples=len(error))
    hit = (rows["pred_station"] == rows["next_station_id"]).to_numpy()
    top = rows.select(pl.col("top3_stations").list.contains(pl.col("next_station_id"))).to_series().to_numpy()
    change = (rows["station_id"] != rows["next_station_id"]).to_numpy()
    if change.sum() != 633457:
        raise ValueError("Не совпало число смен")
    coverage = model.generate_candidates(source.lazy()).select(
        "event_key", "candidate_count",
        pl.col("candidates").list.contains(pl.col("next_station_id")).alias("covered")
    ).collect()
    ordered = rows.select("event_key").join(coverage, on="event_key", validate="1:1", maintain_order="left")
    covered = ordered["covered"].to_numpy()
    return dict(Accuracy=hit.mean(), Top3_Accuracy=top.mean(), Change_Accuracy=hit[change].mean(),
                Change_Top3_Accuracy=top[change].mean(), Same_Accuracy=hit[~change].mean(),
                Same_Top3_Accuracy=top[~change].mean(), Candidate_Recall=covered.mean(),
                Change_Candidate_Recall=covered[change].mean(), mean_candidates=ordered["candidate_count"].mean())


def _summary(task, metrics, candidate):
    if task == "duration":
        return dict(model="CatBoost MAE + RMSE" if candidate else "CatBoost v2",
                    test_samples=metrics["samples"], MAE_min=round(metrics["mae"] / 60, 4),
                    **{k + "_sec": round(metrics[k.lower()], 4) for k in ("MAE", "RMSE", "Bias")})
    return dict(model="CatBoost Change Ranking" if candidate else "CatBoost Candidate Ranking",
                test_samples=1782411, ranking_penalty=None if candidate else .8,
                **{k: round(float(v), 4) for k, v in metrics.items() if not k.startswith("Same_")})


def _write_metrics(reports, task, summary, scores):
    """Исторические ориентиры оставляем в прежних строках, отдельно от новой модели."""
    def update(name, original, values, subset=None):
        path = reports / name
        frame = pl.read_csv(path)
        key = pl.col("model") == original
        if subset:
            key &= pl.col("transition_type") == subset
        values["model"] = summary["model"]
        frame.with_columns([
            pl.when(key | ((pl.col("model") == summary["model"]) &
                           (pl.col("transition_type") == subset if subset else pl.lit(True))))
            .then(pl.lit(value)).otherwise(pl.col(k)).alias(k) for k, value in values.items()
        ]).write_csv(path)

    if task == "duration":
        values = {k: scores[k.lower()] for k in ("MAE", "RMSE", "Bias")}
        values.update(MAE_min_test=scores["mae"] / 60, RMSE_min_test=scores["rmse"] / 60,
                      Bias_min=scores["bias"] / 60)
        if summary["model"] != "CatBoost v2":
            values.update(MAE_min_validation=None, RMSE_min_validation=None, MAE_growth_percent=None)
        update("duration_final_metrics.csv", "CatBoost v2", values)
        return
    for prefix, group in [("", None), ("Same_", "Same Station"), ("Change_", "Station Change")]:
        values = {k + "_test": float(scores[prefix + k]) for k in ("Accuracy", "Top3_Accuracy")}
        if summary["model"] != "CatBoost Candidate Ranking":
            values.update(Accuracy_validation=None, Top3_Accuracy_validation=None)
            if not group:
                values.update(Accuracy_change_pp=None, Top3_Accuracy_change_pp=None)
        update("station_final_transition_metrics.csv" if group else "station_final_metrics.csv",
               "CatBoost Candidate Ranking", values, group)


def evaluate_selected(selection: Path, audit: Path, reports: Path) -> dict:
    """Сравнить с поставкой только после выбора. Повторно совпадающие веса не загружаем."""
    from scripts.freeze_models import COMPONENTS, read_selection
    from .next_station import NextStationPredictor
    from .session_prediction import SessionDurationPredictor

    info, selected = read_selection(selection)
    predictions = reports / "predictions"
    predictions.mkdir(exist_ok=True, parents=True)
    comparison = {}
    for task, cls, filename, count in [
        ("duration", SessionDurationPredictor, "session_duration_dataset", 2147268),
        ("station", NextStationPredictor, "next_station_dataset", 1782411),
    ]:
        decision = info["tasks"][task]
        relative = COMPONENTS[task][0]
        source = reports.parent / "data/processed" / (filename + ".parquet")
        data = pl.scan_parquet(source).filter(pl.col("split") == "test")
        if task == "station":
            data = data.sort(["user_id", "start_time"])
        data = data.collect()
        if len(data) != count or data["event_key"].n_unique() != count or data["event_key"].null_count():
            raise ValueError(f"{task}: не совпали события")
        comparison[task] = {}
        # В чистом клоне повторяем уже сделанный выбор без доступа к соседним папкам.
        roles = ["selected"]
        if decision["accepted"] and selection.parent.name != "config":
            roles.insert(0, "saved")
        for role in roles:
            model = cls((selected if role == "selected" else audit / "reference") / relative)
            rows = _predictions(task, model, data)
            scores = _metrics(task, rows, model, data)
            summary = _summary(task, scores, role == "selected" and decision["accepted"])
            comparison[task][role] = summary
            if role == "selected":
                rows.write_parquet(predictions / f"{task}_test_predictions.parquet")
                _write_metrics(reports, task, summary, scores)
            else:
                rows.write_parquet(audit / f"{task}_saved.parquet")
            del rows, model
        if not decision["accepted"]:
            comparison[task]["saved"] = summary
        del data
    duration = comparison["duration"]
    station = comparison["station"]
    if "saved" in duration and duration["saved"]["MAE_min"] != 27.8406:
        raise ValueError("Не воспроизведена ошибка исходной длительности")
    if "saved" in station and [station["saved"][k] for k in ("Accuracy", "Top3_Accuracy", "Change_Accuracy")] != [.6493, .8200, .0829]:
        raise ValueError("Не воспроизведены точности исходной модели станции")
    summary = json.loads((reports / SUMMARY).read_text())
    summary.update(duration=duration["selected"], next_station=station["selected"])
    (reports / SUMMARY).write_text(json.dumps(summary, indent=4, ensure_ascii=False))
    verify_reports(reports)
    path = audit / "test-comparison.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    previous.update(comparison, historical_refit=dict(mae_min=27.9547, top1=.6472, top3=.8209, change_top1=.107))
    path.write_text(json.dumps(previous, indent=2, ensure_ascii=False))
    return comparison
