"""Run from the project root after generating june_transitions.parquet."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def main():
    folder = Path("reports/anomalies")
    p = pd.read_parquet(folder / "june_transitions.parquet")
    p = p.loc[p.apparent_kmh.notna() & p.distance_km.gt(0)].copy()
    days = sorted(p.start_time.dt.normalize().unique())
    boundary = days[len(days) * 2 // 3]
    early = p.start_time < boundary
    features = np.log1p(p[["distance_km", "gap_seconds"]])
    model = IsolationForest(n_estimators=100, contamination=0.015, random_state=42, n_jobs=-1)
    model.fit(features.loc[early])
    later = p.loc[~early].copy()
    later["if_score"] = -model.decision_function(features.loc[~early])
    later["if_flag"] = later.if_score.gt(0)
    later["rule_flag"] = later.distance_km.ge(10) & later.gap_seconds.between(0, 30, inclusive="right")
    later.to_parquet(folder / "june_holdout_scores.parquet", index=False)
    target = Path("models/anomaly")
    target.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, target / "isolation_forest.joblib")
    print("Holdout starts:", boundary)
    print("Train:", early.sum(), "| Holdout:", len(later))
    print("IF:", later.if_flag.sum(), "| Rule:", later.rule_flag.sum(), "| Both:", (later.if_flag & later.rule_flag).sum())


if __name__ == "__main__":
    main()
