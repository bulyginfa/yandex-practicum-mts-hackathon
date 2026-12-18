"""Сопоставимое обучение моделей длительности без настройки на подтверждении."""

import gc
import hashlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import catboost
import numpy as np
import polars as pl
from catboost import CatBoostRegressor

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT.parent) not in sys.path:
    sys.path.append(str(ROOT.parent))

from scripts.compare_candidates import VERSIONS, pair_predictions, statistics
from scripts.validation_windows import load_protocol

SAMPLE_SHA = "55a9f1bff547b5afe63c12708f8b059ec8d36c13606b9a84b03034b605734b29"
ORDER = ["user_id", "start_time", "end_time", "latitude", "longitude"]


def blend_seconds(mae: np.ndarray, rmse: np.ndarray, weight: float) -> np.ndarray:
    """Смешать прогнозы в исходных единицах до отсечения отрицательных значений."""
    if mae.shape != rmse.shape or not 0 <= weight <= 1:
        raise ValueError("Неверный размер прогноза или вес")
    return np.maximum(0, (1 - weight) * mae + weight * rmse)


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def experiment_folder(task: str) -> Path:
    """Разделить поставку, эксперимент и контрольное воспроизведение."""
    audit = Path(os.environ["AUDIT"]).resolve()
    mode = os.environ.get("MTS_MODE", "experiment")
    if mode == "experiment":
        load_protocol(audit)
        folder = audit / task
    elif mode == "replay":
        selected = json.loads((ROOT.parent / "config/selection.json").read_text())
        if selected["protocol_sha256"] != checksum(ROOT.parent / "config/temporal_validation.json"):
            raise ValueError("Изменён протокол выбранной модели")
        folder = audit / "replay" / task
    else:
        raise ValueError(f"Неизвестный режим {mode}")
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def period(data: pl.LazyFrame, task: str, part: str) -> pl.LazyFrame:
    """Фильтр до чтения столбцов с ответами из других периодов."""
    protocol = load_protocol()
    answer = pl.col(protocol["tasks"][task]["answer"])
    start = pl.col("start_time")
    names = ("train", "tune") if part == "development" else (part,)
    conditions = []
    for name in names:
        left, right = map(datetime.fromisoformat, protocol["windows"][name])
        conditions.append((start >= left) & (answer >= start) & (answer < right))
    return data.filter(pl.any_horizontal(conditions))


def training_sample(rows: pl.DataFrame, size: int, seed: int, expected: str) -> pl.DataFrame:
    """Проверить идентичность выборки v2 до первого вызова fit."""
    if not set(ORDER + ["event_key", "split"]).issubset(rows.columns):
        raise ValueError("Отсутствуют ключи обучения")
    if rows["event_key"].n_unique() != len(rows) or not (rows["split"] == "train").all():
        raise ValueError("Повторы ключей или примесь другой выборки")
    sample = rows.sort(ORDER).sample(n=size, seed=seed)
    hashes = sample.select(ORDER).hash_rows(seed=seed).to_numpy()
    digest = hashlib.sha256(hashes.tobytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"Выборка v2 изменилась: {digest}")
    return sample


def model_inputs(rows, predictor):
    """Те же типы признаков, что в исходном ноутбуке №06."""
    return rows.select([
        pl.col(c).cast(pl.String).fill_null("unknown") if c in predictor.cat_features
        else pl.col(c).cast(pl.Float32)
        for c in predictor.feature_columns
    ]).to_pandas()


def confirm_seconds(predictor, inputs, mae, rmse, weight):
    """Отрицательные значения устраняем после смешивания, как при применении."""
    return [predictor.predict(inputs), np.maximum(mae, 0), blend_seconds(mae, rmse, weight)]


def describe_errors(rows: pl.DataFrame) -> list[dict]:
    """Длительность известна только в отчёте после получения прогноза."""
    result = []
    for label, mask in (
        ("до 1 мин", pl.col("actual") <= 1),
        ("1–30 мин", pl.col("actual").is_between(1, 30, closed="right")),
        ("30–120 мин", pl.col("actual").is_between(30, 120, closed="right")),
        ("свыше 120 мин", pl.col("actual") > 120),
    ):
        subset = rows.filter(mask)
        for name in VERSIONS:
            error = subset[name] - subset["actual"]
            result.append(dict(group=label, model=name, rows=len(error),
                               bias=error.mean(), mae=error.abs().mean()))
    return result


def replay_recipe(task, path=ROOT.parent / "config/selection.json"):
    """При повторе берём число деревьев из принятого протокола, без нового поиска."""
    if os.environ.get("MTS_MODE") != "replay":
        return {}
    return json.loads(path.read_text())["tasks"][task]["recipe"]


def candidate_config(original, weight, trees, size):
    config = {k: v for k, v in original.items() if not k.startswith("validation_")
              and k != "training_time_sec"}
    config.update(model="CatBoost MAE + RMSE", rmse_weight=weight,
                  tree_count=trees["MAE"], rmse_tree_count=trees["RMSE"],
                  best_iteration=trees["MAE"] - 1, validation_samples=size)
    return config


def run_duration(output: Path) -> dict:
    """Сохранить попытки настройки, зафиксировать вес и открыть подтверждение."""
    from .session_prediction import SessionDurationPredictor

    protocol = load_protocol()
    config = protocol["tasks"]["duration"]
    predictor = SessionDurationPredictor()
    input_path = predictor.processed_dir / "session_duration_dataset.parquet"
    data = pl.scan_parquet(input_path)
    train = training_sample(period(data, "duration", "train").collect(),
                            config["sample_size"], protocol["seed"], SAMPLE_SHA)
    tune = period(data, "duration", "tune").sort(ORDER).collect()
    x, y = model_inputs(train, predictor), train["duration_sec"].to_numpy()
    val, target = model_inputs(tune, predictor), tune["duration_sec"].to_numpy()
    del train, tune
    gc.collect()
    folder = output / "candidate"
    folder.mkdir(exist_ok=True)
    params = dict(iterations=800, depth=8, learning_rate=0.07, l2_leaf_reg=5,
                  cat_features=predictor.cat_features, random_seed=protocol["seed"],
                  eval_metric="MAE", early_stopping_rounds=50, thread_count=3,
                  verbose=50, allow_writing_files=False)
    models = {}
    files = {"MAE": "best_duration_model.cbm", "RMSE": "duration_rmse.cbm"}
    frozen = replay_recipe("duration")
    checkpoint = os.environ.get("MTS_DURATION_CHECKPOINT")
    for loss, filename in files.items():
        training = params.copy()
        if frozen:
            training.update(iterations=frozen["trees"][loss], early_stopping_rounds=None)
        model = CatBoostRegressor(loss_function=loss, **training)
        path = folder / filename
        if checkpoint:
            # При повторе отчёта после сбоя используем только проверенные веса.
            if checksum(path) != json.loads(Path(checkpoint).read_text())[filename]:
                raise ValueError("Вес контрольной точки изменён")
            model.load_model(str(path))
        else:
            model.fit(x, y, eval_set=(val, target), use_best_model=not frozen)
            model.save_model(str(path))
            (output / f"{loss}.json").write_text(json.dumps(model.get_evals_result()))
        models[loss] = model
    del x
    a, b = [m.predict(val) for m in models.values()]
    attempts = [
        dict(weight=w, mae=float(np.abs(blend_seconds(a, b, w) - target).mean() / 60))
        for w in [0., *config["weights"]]
    ]
    weight = (frozen["weight"] if frozen else
              min(attempts[1:], key=lambda row: (row["mae"], row["weight"]))["weight"])
    trees = {name: m.tree_count_ for name, m in models.items()}
    (output / "tuning.json").write_text(json.dumps(dict(attempts=attempts, weight=weight, trees=trees)))
    settings = candidate_config(predictor.model_config, weight, trees, len(target))
    (folder / "duration_model_config.json").write_text(json.dumps(settings, indent=2))
    del val
    gc.collect()

    confirm = period(data, "duration", "confirm").sort(ORDER).collect()
    features = model_inputs(confirm, predictor)
    a, b = [m.predict(features) for m in models.values()]
    predictions = confirm_seconds(predictor, features, a, b, weight)
    events = confirm.select("event_key", pl.col("user_id").alias("group_id"),
                            pl.col("start_time").alias("start"), pl.col("end_time").alias("known_at"),
                            (pl.col("duration_sec") / 60).alias("actual"),
                            (pl.col("duration_sec") > 7200).alias("slice"))
    rows = pair_predictions(events, *[
        events.with_columns(pl.Series(name, values / 60))
        for name, values in zip(VERSIONS, predictions)
    ])
    rows.write_parquet(output / "confirm.parquet")
    result = dict(sample_sha256=SAMPLE_SHA, input_sha256=checksum(input_path),
                  catboost=catboost.__version__, polars=pl.__version__, params=params,
                  sizes=dict(train=len(y), tune=len(target), confirm=len(rows)),
                  attempts=attempts, weight=weight, trees=trees,
                  importance=dict(zip(predictor.feature_columns, models["MAE"].get_feature_importance())),
                  by_duration=describe_errors(rows),
                  metrics={name: statistics("duration", rows, name)[0] for name in VERSIONS},
                  candidate={p.name: checksum(p) for p in folder.iterdir()},
                  saved={p.name: checksum(p) for p in predictor.model_dir.iterdir() if p.is_file()})
    (output / "experiment.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    return result
