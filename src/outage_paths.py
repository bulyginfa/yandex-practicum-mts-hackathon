"""Пути к исходным данным, результатам ноутбуков и файлам приложения."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TOWER_DIR = ROOT / "tower_load"
RAW_DIR = ROOT / "data" / "raw" / "Shanghai-Telcome-Six-Months-DataSet"
OUTAGES_DIR = ROOT / "data" / "interim" / "outages"
NOTEBOOK_DIR = OUTAGES_DIR / "notebooks"

SESSION_FILENAMES = (
    "data_6.1~6.15.xlsx",
    "data_6.16~6.30.xlsx",
    "data_7.1~7.15.xlsx",
    "data_7.16~7.31.xlsx",
    "data_8.1~8.15.xlsx",
    "data_8.16~8.31.xlsx",
    "data_9.1~9.15.xlsx",
    "data_9.16~9.30.xlsx",
    "data_10.1~10.15.xlsx",
    "data_10.16~10.31.xlsx",
    "data_11.1~11.15.xlsx",
    "data_11.16~11.30.xlsx",
)

# В репозитории и в архиве приложения структура каталогов одинакова.
DATA = Path("data/processed")
MODELS = Path("models/outage")
DATA_DIR = ROOT / DATA
MODEL_DIR = ROOT / MODELS
