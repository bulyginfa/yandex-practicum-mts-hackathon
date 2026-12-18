"""Два способа ранжирования одного и того же набора станций."""

import json
from pathlib import Path

import catboost
import polars as pl
from catboost import CatBoostClassifier

from .duration_experiment import checksum, period, replay_recipe
from .next_station import NextStationPredictor
from scripts.compare_candidates import VERSIONS, pair_predictions, statistics


def rank_with_change(pairs: pl.DataFrame, p_change: pl.DataFrame) -> pl.DataFrame:
    """Распределить вероятность смены между уникальными альтернативами."""
    scores = pairs.select("event_id", "station_id", "candidate_id", "score").group_by(
        "event_id", "station_id", "candidate_id"
    ).agg(pl.col("score").max().clip(lower_bound=0))
    prob = p_change["p_change"]
    if (prob.null_count() or not prob.is_between(0, 1).all()
            or p_change["event_id"].n_unique() != len(prob)):
        raise ValueError("Нужна одна вероятность смены для каждого события")
    scores = scores.join(p_change.select("event_id", "p_change"), on="event_id", how="left")
    current = pl.col("candidate_id") == pl.col("station_id")
    if (scores["p_change"].null_count() or scores.filter(current).height != len(prob)
            or scores["event_id"].n_unique() != len(prob)):
        raise ValueError("Пропущена текущая станция или вероятность смены")
    n = pl.len().over("event_id") - 1
    total = pl.when(current).then(0).otherwise(pl.col("score")).sum().over("event_id")
    fraction = pl.when(total > 0).then(pl.col("score") / total).otherwise(1 / n)
    adjusted = (pl.when(n == 0).then(1.).when(current).then(1 - pl.col("p_change"))
                .otherwise(pl.col("p_change") * fraction))
    return (
        scores.with_columns(adjusted.round(12).alias("adjusted"))
        .sort(["event_id", "adjusted", "candidate_id"], descending=[False, True, False])
        .group_by("event_id", maintain_order=True)
        .agg(pl.col("station_id").first(), pl.col("candidate_id").first().alias("pred_station"),
             pl.col("candidate_id").head(3).alias("top3_stations"))
    )


def change_features(frame: pl.DataFrame, features: list[str], categories: list[str]):
    """Сформировать вход модели смены только из доступных на старте признаков."""
    forbidden = {"event_key", "next_station_id", "next_start_time", "end_time", "duration_sec"}
    if forbidden.intersection(features):
        raise ValueError("Недопустимый вход классификатора смены")
    return frame.select([
        pl.col(c).cast(pl.String).fill_null("unknown") if c in categories
        else pl.col(c).cast(pl.Float32) for c in features
    ]).to_pandas()


def train_change(train, tune, features, categories) -> CatBoostClassifier:
    """Аналогичная ранжированию ранняя остановка на первой половине сентября."""
    def sample(rows):
        return (change_features(rows, features, categories),
                (rows["station_id"] != rows["next_station_id"]).cast(pl.UInt8).to_numpy())

    frozen = replay_recipe("station")
    trees = frozen["trees"]["change"] if frozen else 600
    model = CatBoostClassifier(iterations=trees, depth=6, learning_rate=0.1, l2_leaf_reg=5,
                               loss_function="Logloss", random_seed=42, cat_features=categories,
                               early_stopping_rounds=None if frozen else 50, thread_count=3, allow_writing_files=False,
                               verbose=50)
    return model.fit(*sample(train), eval_set=sample(tune), use_best_model=not frozen)


def _forecasts(model: NextStationPredictor, rows: pl.DataFrame, name: str) -> pl.DataFrame:
    """Позиционные ID относятся к одному пакету. Снаружи соединяем по ключу."""
    parts = []
    for batch in rows.iter_slices(20_000):
        prediction = model.predict(batch.select(model.feature_columns))
        ordered = batch.select("event_key").with_row_index("event_id").join(
            prediction, on="event_id", how="inner", validate="1:1"
        )
        parts.append(ordered.select("event_key", pl.col("top3_stations").alias(name)))
    return pl.concat(parts)


def evaluate_station(data, ranker, change, tables, train, tune, output: Path) -> dict:
    """Зафиксировать комплект, затем оценить все события второй половины сентября."""
    saved = NextStationPredictor()
    folder = output / "candidate"
    folder.mkdir(exist_ok=True)
    for name, table in tables.items():
        table.write_parquet(folder / f"{name}_candidates.parquet")
    ranker.save_model(str(folder / saved.config["model_file"]))
    change.save_model(str(folder / "change_model.cbm"))
    config = saved.config | dict(method="change_probability", change_model="change_model.cbm",
                                 validation_events=len(tune), tree_count=ranker.tree_count_,
                                 best_iteration=ranker.get_best_iteration())
    for key in ("training_time_sec", "validation_accuracy", "validation_top3_accuracy"):
        config.pop(key, None)
    (folder / "station_model_config.json").write_text(json.dumps(config, indent=2))
    refit = NextStationPredictor(folder)
    refit.change_model = None
    candidate = NextStationPredictor(folder)
    confirm = period(data, "station", "confirm").sort(["user_id", "start_time"]).collect()
    events = confirm.select("event_key", pl.col("user_id").alias("group_id"),
                            pl.col("start_time").alias("start"), pl.col("next_start_time").alias("known_at"),
                            pl.col("next_station_id").alias("actual"),
                            (pl.col("station_id") != pl.col("next_station_id")).alias("slice"))
    forecasts = [
        events.join(_forecasts(model, confirm, name), on="event_key", validate="1:1")
        for model, name in zip((saved, refit, candidate), VERSIONS)
    ]
    rows = pair_predictions(events, *forecasts)
    coverage = candidate.generate_candidates(confirm.lazy()).select(
        "event_key", pl.col("candidates").list.contains(pl.col("next_station_id")).alias("covered"),
        pl.concat_list("station_id").alias("repeat"),
        pl.coalesce(pl.col("favorite_candidates").list.head(3),
                    pl.concat_list("station_id")).alias("favorite"),
    ).collect()
    rows = rows.join(coverage, on="event_key", how="left", validate="1:1")
    rows.write_parquet(output / "confirm.parquet")
    result = dict(
        sizes=dict(train=len(train), tune=len(tune), confirm=len(confirm)),
        unique_events=rows["event_key"].n_unique(), catboost=catboost.__version__, polars=pl.__version__,
        trees=dict(ranking=ranker.tree_count_, change=change.tree_count_),
        input_sha256=checksum(saved.processed_dir / "next_station_dataset.parquet"),
        params=dict(ranking=ranker.get_params(), change=change.get_params()),
        effective_params=dict(ranking=ranker.get_all_params(), change=change.get_all_params()),
        coverage=dict(all=rows["covered"].mean(), change=rows.filter(pl.col("slice"))["covered"].mean()),
        metrics={name: statistics("station", rows, name)[0] for name in (*VERSIONS, "favorite", "repeat")},
        saved={p.name: checksum(p) for p in saved.model_dir.iterdir() if p.is_file()},
        candidate={p.name: checksum(p) for p in folder.iterdir()},
    )
    (output / "experiment.json").write_text(json.dumps(result, indent=2))
    return result
