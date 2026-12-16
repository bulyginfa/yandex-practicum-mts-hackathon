"""Build consecutive session pairs within each user for one input parquet."""
import zipfile
import io
import joblib
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def build_pairs(frame):
    frame = frame.rename(columns={"user id": "user_id", "start time": "start_time", "end time": "end_time"})
    fields = ["user_id", "start_time", "end_time", "latitude", "longitude"]
    rows = frame[fields].drop_duplicates().dropna(subset=["user_id", "start_time"]).copy()
    rows = rows.sort_values(["user_id", "start_time", "end_time"], kind="stable")
    rows["tied_start"] = rows.duplicated(["user_id", "start_time"], keep=False)
    prev = rows.groupby("user_id", sort=False).shift()
    pairs = rows.join(prev.add_prefix("previous_"))
    pairs = pairs.loc[pairs.previous_start_time.notna()].copy()
    gap = (pairs.start_time - pairs.previous_end_time).dt.total_seconds()
    pairs["gap_seconds"] = gap
    valid = pd.Series(True, index=pairs.index)
    for prefix in ("", "previous_"):
        valid &= pairs[prefix + "latitude"].between(30.5, 31.9)
        valid &= pairs[prefix + "longitude"].between(120.8, 122.2)
    lat = np.radians(pairs.latitude)
    prev_lat = np.radians(pairs.previous_latitude)
    delta_lon = np.radians(pairs.longitude - pairs.previous_longitude)
    a = np.sin((lat-prev_lat)/2)**2 + np.cos(lat)*np.cos(prev_lat)*np.sin(delta_lon/2)**2
    pairs["distance_km"] = (12742*np.arcsin(np.sqrt(a.clip(0, 1)))).where(valid)
    usable = gap.gt(0) & ~pairs.tied_start & pairs.previous_tied_start.eq(False)
    usable &= pairs.end_time.ge(pairs.start_time) & pairs.previous_end_time.ge(pairs.previous_start_time)
    pairs["apparent_kmh"] = pairs.distance_km * 3600 / gap.where(usable)
    return pairs


def score(pairs, model):
    usable = pairs.apparent_kmh.notna() & pairs.distance_km.gt(0)
    result = pairs.loc[usable].copy()
    result["if_score"] = -model.decision_function(np.log1p(result[["distance_km", "gap_seconds"]]))
    result["if_flag"] = result.if_score.gt(0)
    result["rule_flag"] = result.distance_km.ge(10) & result.gap_seconds.between(0, 30, inclusive="right")
    return result


def summary(frame):
    return {"eligible": len(frame), "model_pct": 100 * frame.if_flag.mean(),
            "rule_pct": 100 * frame.rule_flag.mean(),
            "both_pct": 100 * (frame.rule_flag & frame.if_flag).mean()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    out = root / "reports/anomalies"
    model = joblib.load(root / "models/anomaly/isolation_forest.joblib")
    old = pd.read_parquet(out / "june_holdout_scores.parquet", columns=["if_flag", "rule_flag"])
    with zipfile.ZipFile(args.archive) as archive:
        names = {n.replace(chr(92), "/"): n for n in archive.namelist()}
        frames = []
        for half in ("6.1~6.15", "6.16~6.30"):
            suffix = f"data/interim/data_{half}.parquet"
            matches = [n for key, n in names.items() if key.endswith(suffix)]
            if len(matches) != 1:
                raise ValueError(f"Expected one {suffix} in {args.archive}")
            frames.append(pd.read_parquet(io.BytesIO(archive.read(matches[0]))))
    pairs = build_pairs(pd.concat(frames, ignore_index=True))
    period = pairs.start_time.ge("2014-06-16") & pairs.start_time.lt("2014-07-01")
    new = score(pairs.loc[period], model)
    stats = pd.DataFrame([summary(old), summary(new)], index=["10-15 June", "16-30 June"])
    stats.to_csv(out / "june_period_comparison.csv", index_label="period")
    print(stats.round(2).to_string())


if __name__ == "__main__":
    main()
