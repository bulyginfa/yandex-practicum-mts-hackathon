"""Парная проверка четырёх заранее заданных гипотез на второй половине сентября."""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl

from .validation_windows import load_protocol

IDENTITY = ["event_key", "group_id", "start", "known_at", "actual", "slice"]
VERSIONS = ("saved", "refit", "candidate")


def pair_predictions(events: pl.DataFrame, *forecasts: pl.DataFrame) -> pl.DataFrame:
    """Сохранить порядок источника и потребовать совпадения всех полей события."""
    result = events
    for table in (events, *forecasts):
        if (table.is_empty() or table.height != events.height
                or table["event_key"].n_unique() != table.height
                or any(table.select(IDENTITY).null_count().row(0))):
            raise ValueError("Неполная выборка или повтор ключа")
    for forecast in forecasts:
        result = result.join(forecast, on=IDENTITY, how="inner", validate="1:1", maintain_order="left")
        if result.height != events.height:
            raise ValueError("Не совпадают ключи, группы, время, срез или ответы")
    return result


def interval(gains: np.ndarray, settings: dict) -> list[float] | None:
    """Не заменять неопределённые выигрыши нулями."""
    valid = np.isfinite(gains)
    if not valid.any() or (~valid).sum() > settings["max_undefined"]:
        return None
    return np.quantile(gains[valid], settings["quantiles"]).tolist()


def _ratio(num: int, den: int) -> float:
    return float(num / den) if den else 0.0


def statistics(task: str, rows: pl.DataFrame, name: str) -> tuple[dict, np.ndarray]:
    """Метрики и вклады строк в числитель и знаменатель основной метрики."""
    actual = rows["actual"].to_numpy()
    mask = rows["slice"].to_numpy()
    if task == "station":
        top = rows[name].list.first().to_numpy() == actual
        hit = rows.select(pl.col(name).list.contains(pl.col("actual"))).to_series().to_numpy()
        if rows.select((pl.col(name).list.len().is_between(1, 3)
                        & (pl.col(name).list.n_unique() == pl.col(name).list.len())).all()).item() is not True:
            raise ValueError("Ожидается от одной до трёх разных станций")
        metrics = dict(top1=float(top.mean()), top3=float(hit.mean()),
                       change_top1=_ratio(top[mask].sum(), mask.sum()),
                       change_top3=_ratio(hit[mask].sum(), mask.sum()))
        return metrics, np.column_stack((top & mask, mask))
    pred = rows[name].to_numpy()
    if not np.isfinite(pred).all() or (pred < 0).any():
        raise ValueError("Некорректный прогноз")
    if task == "outage_priority":
        threshold = rows[name + "_threshold"].to_numpy()
        if (not np.isfinite(threshold).all() or threshold.min() != threshold.max()
                or not 0 <= threshold[0] <= 1 or pred.max() > 1 or not np.array_equal(actual, mask)):
            raise ValueError("Несогласованные вероятности, порог или класс")
        positive = pred >= threshold
        tp = int((positive & mask).sum())
        fp, fn = int(positive.sum()) - tp, int(mask.sum()) - tp
        metrics = dict(tp=tp, fp=fp, fn=fn, tn=len(rows) - tp - fp - fn,
                       precision=_ratio(tp, tp + fp), recall=_ratio(tp, tp + fn),
                       f1=_ratio(2 * tp, 2 * tp + fp + fn), share=float(positive.mean()))
        return metrics, np.column_stack((2 * (positive & mask), positive.astype(int) + mask))
    error = pred - actual
    absolute = np.abs(error)
    metrics = dict(mae=float(absolute.mean()), rmse=float(np.sqrt(np.mean(error**2))),
                   bias=float(error.mean()), abs_bias=abs(float(error.mean())),
                   long_mae=_ratio(absolute[mask].sum(), mask.sum()),
                   other_mae=_ratio(absolute[~mask].sum(), (~mask).sum()),
                   underestimated=float((error < 0).mean()))
    included = mask if task == "outage_time" else np.ones(len(rows), dtype=bool)
    return metrics, np.column_stack((absolute * included, included))


def _gain(totals: np.ndarray, direction: int, outage: bool) -> np.ndarray:
    """Отношение сумм сохраняет вес каждого события при повторе группы."""
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = direction * (totals[..., 2] / totals[..., 3] - totals[..., 0] / totals[..., 1])
    if outage:
        gain = np.where((totals[..., 4] > 0) & (totals[..., 5] > 0), gain, np.nan)
    return gain


def decide(task: str, rows: pl.DataFrame, protocol: dict) -> dict:
    """Сравнить кандидата с переобученной схемой и проверить ограничения поставки."""
    config = protocol["tasks"][task]
    settings = protocol["bootstrap"]
    pair_predictions(rows)
    left, right = map(datetime.fromisoformat, protocol["windows"]["confirm"])
    if (rows["start"].min() < left or rows["known_at"].max() >= right
            or (rows["known_at"] < rows["start"]).any()):
        raise ValueError("Событие за пределами подтверждения")
    if (rows["slice"].dtype != pl.Boolean or not rows["actual"].is_finite().all()
            or any(rows[name].null_count() for name in VERSIONS)):
        raise ValueError("Неверный срез, ответ или отсутствующий прогноз")
    outage = task.startswith("outage_")
    direction = -1 if task in ("duration", "outage_time") else 1
    metrics, contributions = {}, {}
    for version in VERSIONS:
        metrics[version], contributions[version] = statistics(task, rows, version)
    groups, index = np.unique(rows["group_id"].to_numpy(), return_inverse=True)
    mask = rows["slice"].to_numpy()
    values = np.column_stack((contributions["refit"], contributions["candidate"], mask, ~mask))
    totals = np.zeros((len(groups), values.shape[1]))
    np.add.at(totals, index, values)
    rng = np.random.default_rng(protocol["seed"])
    gains = np.empty(settings["repeats"])
    for start in range(0, len(gains), 32):
        chunk = gains[start:start + 32]
        sample = rng.integers(len(groups), size=(len(chunk), len(groups)))
        chunk[:] = _gain(totals[sample].sum(axis=1), direction, outage)
    bounds = interval(gains, settings)
    reasons, leave = [], {}
    if bounds is None or bounds[0] <= protocol["selection"]["min_gain_exclusive"]:
        reasons.append("Интервал не подтверждает выигрыш")
    if outage:
        stations = np.flatnonzero(totals[:, 4])
        if (mask.sum() < settings["min_long"] or len(stations) < settings["min_stations"]
                or mask.all()):
            reasons.append("Недостаточно долгих случаев, станций или классов")
        for i in stations:
            delta = float(_gain(totals.sum(axis=0) - totals[i], direction, True))
            leave[str(groups[i])] = delta if np.isfinite(delta) else None
        if any(value is None or value <= 0 for value in leave.values()):
            reasons.append("Выигрыш не сохраняется при исключении станции")
    for base in ("refit", "saved"):
        for key in config["guards"] + [config["metric"]]:
            if direction * (metrics["candidate"][key] - metrics[base][key]) < 0:
                reasons.append(f"Ухудшение {key} относительно {base}")
    return dict(task=task, version=protocol["version"], accepted=not reasons,
                decision="keep" if reasons else "accept", selected="saved" if reasons else "candidate",
                reasons=reasons or ["Выигрыш подтверждён, ограничения выполнены"],
                rows=len(rows), groups=len(groups), slice_count=int(mask.sum()), metrics=metrics,
                interval=bounds, undefined=int((~np.isfinite(gains)).sum()), leave_one_out=leave,
                metric=config["metric"], guards=config["guards"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--task", choices=load_protocol()["tasks"], required=True)
    args = parser.parse_args()
    protocol = load_protocol(args.audit)
    folder = args.audit / args.task
    path = folder / "confirm.parquet"
    decision = decide(args.task, pl.read_parquet(path), protocol)
    decision["protocol_sha256"] = (args.audit / "protocol.sha256").read_text().strip()
    for file in (path, folder / "experiment.json"):
        with file.open("rb") as stream:
            decision[file.stem + "_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
    text = json.dumps(decision, indent=2, allow_nan=False, ensure_ascii=False)
    (folder / "decision.json").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
