"""Build consecutive session pairs within each user for one input parquet."""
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sessions = pd.read_parquet(args.source)
    result = build_pairs(sessions)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.output, index=False)
    print("Sessions:", len(sessions), "Pairs:", len(result), "Valid speed:", result.apparent_kmh.count())
    print("Negative gaps:", (result.gap_seconds < 0).sum(), "Zero gaps:", (result.gap_seconds == 0).sum())
