
from pathlib import Path

import polars as pl


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

files = [
    "sessions_clean.parquet",
    "station_mapping.parquet",
]

for filename in files:
    path = DATA_DIR / filename
    df = pl.scan_parquet(path)

    print("\n" + "=" * 60)
    print(f"Файл: {filename}")

    print("\nСтолбцы и типы данных:")
    for name, dtype in df.collect_schema().items():
        print(f"  {name}: {dtype}")

    print("\nКоличество строк:")
    print(df.select(pl.len()).collect().item())

    print("\nПервые 5 строк:")
    print(df.head(5).collect())

    print("\nКоличество пропусков:")
    print(df.null_count().collect())