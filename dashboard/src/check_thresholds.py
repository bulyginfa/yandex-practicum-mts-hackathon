from pathlib import Path

import pandas as pd

report = Path(__file__).resolve().parents[1] / "reports" / "anomalies"
events = pd.read_parquet(report / "june_holdout_scores.parquet",
                         columns=["distance_km", "gap_seconds", "if_flag"])
rows = []
for km, seconds in [(5, 30), (10, 30), (15, 30), (10, 15), (10, 60)]:
    flagged = (events.distance_km >= km) & events.gap_seconds.between(0, seconds, inclusive="right")
    rows.append({
        "min_distance_km": km, "max_gap_seconds": seconds,
        "transitions": len(events), "rule_flags": int(flagged.sum()),
        "rule_percent": round(100 * flagged.mean(), 2),
        "both_flags": int((flagged & events.if_flag).sum()),
    })
summary = pd.DataFrame(rows)
summary.to_csv(report / "threshold_sensitivity.csv", index=False)
print(summary.to_string(index=False))
