"""Контроль календарного покрытия на исходных весах."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .anomaly_rules import FLAGS, fit_rules, legacy, score_events
from .check_thresholds import boundary_examples, sensitivity, summarize
from .fit_anomalies import fit_model, training_pairs
from .transitions import CUTOFF, END, FILES, PERIODS, build_pairs, load_june

ROOT = Path(__file__).resolve().parents[1]
KEY = ["event_key", "previous_event_key"]


def score(pairs: pd.DataFrame, model) -> pd.DataFrame:
    """Прежняя пригодность и прежнее правило для сопоставления версий."""
    result = pairs.loc[pairs.apparent_kmh.notna() & pairs.distance_km.gt(0)].copy()
    result["if_score"] = -model.decision_function(np.log1p(result[["distance_km", "gap_seconds"]]))
    result["if_flag"] = result.if_score.gt(0)
    result["rule_flag"] = legacy(result.distance_km, result.gap_seconds)
    return result


def reference(folder: Path, output: Path) -> None:
    """Сопоставить две старые выборки и полное покрытие по обоим концам пары."""
    model = joblib.load(ROOT / "models/anomaly/isolation_forest.joblib")
    rows = load_june(folder)
    pairs = build_pairs(rows)
    summary = {"context_before_june": int((rows.start_time < "2014-06-01").sum())}
    differences, results = [], []
    for i, (start, end) in enumerate(PERIODS, 1):
        previous = build_pairs(pd.concat(
            [pd.read_parquet(folder / name) for name in FILES[:i]], ignore_index=True
        ))
        part = pairs.loc[pairs.start_time.between(start, end, inclusive="left")]
        new = score(part.loc[~part.invalid_time], model)
        old = score(previous.loc[~previous.invalid_time & previous.start_time.between(start, end, inclusive="left")], model)
        old["flag"] = old.if_flag | old.rule_flag
        new["flag"] = new.if_flag | new.rule_flag
        diff = old[KEY + ["flag"]].merge(
            new[KEY + ["flag"]], on=KEY, how="outer", validate="1:1",
            suffixes=("_old", "_new"), indicator=True,
        )
        differences.append(diff.loc[diff._merge.ne("both") | diff.flag_old.ne(diff.flag_new)])
        results.append(new)
        summary[str(start.date())] = {
            "old": [len(old), int(old.flag.sum())], "new": [len(new), int(new.flag.sum())],
            **{name: int(part[name].sum()) for name in (
                "invalid_coordinates", "ambiguous", "invalid_time", "overlap"
            )},
            "zero_gap": int(part.gap_seconds.eq(0).sum()),
        }
    pd.concat(differences).to_parquet(output / "changed_pairs.parquet", index=False)
    pd.concat(results).to_parquet(output / "scores.parquet", index=False)
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)


def candidate(folder: Path, output: Path) -> None:
    """Сначала сохранить настройки и модель, затем оценить два периода."""
    rows = load_june(folder)
    pairs = build_pairs(rows)
    history = rows.loc[rows.start_time < CUTOFF]
    rules = fit_rules(history)
    train = training_pairs(pairs)
    excluded = pairs.loc[(pairs.start_time < CUTOFF) & pairs.end_time.ge(CUTOFF)
                         & pairs.apparent_kmh.notna() & pairs.distance_km.gt(0)]
    excluded[KEY + ["start_time", "end_time"]].to_parquet(
        output / "excluded_train.parquet", index=False
    )
    table = sensitivity(history, train, rules)
    table.to_csv(output / "threshold_sensitivity.csv", index=False)
    print(table.to_string(index=False), flush=True)
    (output / "thresholds.json").write_text(json.dumps(rules, indent=2))
    model = fit_model(pairs)
    joblib.dump(model, output / "isolation_forest.joblib")

    scored = score(pairs, model)
    result = score_events(rows, scored, rules, as_of=END - pd.Timedelta(microseconds=1))
    result = result.loc[result.start_time >= CUTOFF].copy()
    old = score(pairs.loc[pairs.start_time >= CUTOFF],
                joblib.load(ROOT / "models/anomaly/isolation_forest.joblib"))
    movements = result.loc[result.movement_known_at.notna()]
    diff = old[KEY + ["if_flag", "rule_flag"]].merge(
        movements[KEY + ["if_flag", "rule_flag"]], on=KEY, how="outer", validate="1:1",
        suffixes=("_old", "_new"), indicator=True
    )
    if diff._merge.ne("both").any() or diff.rule_flag_old.ne(diff.rule_flag_new).any():
        raise ValueError("Изменились ключи переходов или прежнее правило")
    changed = diff.loc[diff.if_flag_old.ne(diff.if_flag_new)]
    changed.to_parquet(output / "changed_flags.parquet", index=False)
    result.to_parquet(output / "june_holdout_scores.parquet", index=False)
    summary = {"train": len(train), "changed_if": len(changed)}
    comparison = []
    examples = []
    for start, end in PERIODS:
        frame = result.loc[result.start_time.between(start, end, inclusive="left")]
        period = str(start.date())
        stats = summarize(frame)
        summary[period] = stats
        for flag in FLAGS:
            comparison.append(dict(period=period, reason=flag, **stats[flag]))
            examples.append(boundary_examples(frame, flag, rules).assign(period=period))
    pd.concat(examples).to_parquet(output / "examples.parquet", index=False)
    pd.DataFrame(comparison).to_csv(output / "june_period_comparison.csv", index=False)
    (output / "anomaly_summary.json").write_text(json.dumps(summary, indent=2))
    print("Обучение", len(train), "изменений IF", len(changed))
    print(pd.DataFrame(comparison).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--mode", choices=["reference", "candidate"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    action = reference if args.mode == "reference" else candidate
    action(args.input, args.output)


if __name__ == "__main__":
    main()
