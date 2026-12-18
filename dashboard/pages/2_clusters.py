import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from pyarrow import ArrowException


def load_profiles(report):
    """Проверяем численность групп и признаки до вывода сводки."""
    metrics = json.loads((report / "clustering_final_metrics.json").read_text(encoding="utf-8"))
    names = metrics["cluster_names"]
    if not isinstance(names, dict) or not all(isinstance(names[key], str) for key in ["0", "1", "-1"]):
        raise ValueError("Неполный список групп")
    for key in ("clustered_users", "total_users", "unassigned_users"):
        if type(metrics[key]) is not int or metrics[key] < 0:
            raise ValueError("Неверная численность групп")
    if metrics["clustered_users"] + metrics["unassigned_users"] != metrics["total_users"]:
        raise ValueError("Не совпадает количество пользователей")
    for key, lower in (("silhouette", -1), ("pca_explained_variance", 0)):
        if type(metrics[key]) not in (int, float) or not lower <= metrics[key] <= 1:
            raise ValueError(f"Недопустимое значение {key}")

    fields = ["users", "active_days", "sessions_per_active_day", "unique_stations"]
    profiles = pd.read_csv(report / "cluster_profiles_median.csv",
                           usecols=["cluster", "cluster_name", *fields]).sort_values("cluster")
    if profiles.cluster.tolist() != [0, 1] or not pd.api.types.is_integer_dtype(profiles.users):
        raise ValueError("Ожидалось два профиля групп")
    if not np.isfinite(profiles[fields]).all().all() or (profiles[fields] < 0).any().any():
        raise ValueError("Неверные характеристики групп")
    if profiles.users.sum() != metrics["clustered_users"]:
        raise ValueError("Не совпадает численность групп")
    return metrics, profiles


st.set_page_config(page_title="Группы", layout="wide")
root = Path(__file__).resolve().parents[1]
report = root / "reports/user_clustering"
try:
    metrics, profiles = load_profiles(report)
except (OSError, ValueError, KeyError, TypeError):
    st.error("Проверьте clustering_final_metrics.json и cluster_profiles_median.csv. "
             "Восстановите оба файла из одной сборки и обновите страницу.")
    st.stop()
names = metrics["cluster_names"]
if not profiles.cluster.astype(str).map(names).equals(profiles.cluster_name):
    st.error("Названия групп в профилях и метриках различаются. Обновите оба файла.")
    st.stop()
st.title("Кластеры пользователей")
st.write(f"KMeans распределил {metrics['clustered_users']:,} из {metrics['total_users']:,} пользователей по двум группам.".replace(",", " "))
for column, row in zip(st.columns(2), profiles.itertuples()):
    column.metric(row.cluster_name, int(row.users))
st.write(f"Недостаточно данных для присвоения группы у {metrics['unassigned_users']} пользователей.")
st.subheader("Чем отличаются группы")
st.caption("Медианы за весь период данных, включая сессии, начавшиеся 31 мая 2014 года. "
           "Профили не входят в признаки прогнозных моделей.")
table = profiles.set_index("cluster_name")
table.index.name = "Группа"
st.dataframe(table[["active_days", "sessions_per_active_day", "unique_stations"]].rename(columns={
    "active_days": "Активных дней", "sessions_per_active_day": "Сессий за активный день",
    "unique_stations": "Посещённых станций",
}).round(2))
try:
    with Image.open(report / "figures/clusters_pca.png") as image:
        image.load()
        st.image(image)
except (OSError, ValueError, Image.DecompressionBombError):
    st.warning("Для просмотра графика восстановите файл figures/clusters_pca.png из отчёта о группах.")
st.caption(f"Коэффициент силуэта {metrics['silhouette']:.2f} указывает на умеренную разделимость групп. На графике две главные компоненты объясняют {metrics['pca_explained_variance']:.1%} вариации признаков.")

source = root / "data/processed/user_clusters.parquet"
if source.is_file():
    with st.expander("Найти группу пользователя"):
        user_id = st.text_input("Идентификатор пользователя")
        if user_id:
            try:
                users = pd.read_parquet(source, columns=["user_id", "cluster", "cluster_name"])
            except (OSError, ValueError, KeyError, ArrowException):
                st.error("Проверьте файл назначений user_clusters.parquet.")
                st.stop()
            found = users.loc[users.user_id.astype(str) == user_id.strip()]
            if found.empty:
                st.info("Пользователь отсутствует в выгрузке.")
            elif (len(found) != 1 or not pd.api.types.is_integer_dtype(found.cluster)
                  or not found.cluster.isin([-1, 0, 1]).all()
                  or not found.cluster.astype(str).map(names).equals(found.cluster_name)):
                st.error("Назначения и профили расходятся. Обновите user_clusters.parquet.")
            elif found.cluster.iloc[0] == -1:
                st.info("Недостаточно данных для определения группы.")
            else:
                matched = found[["cluster", "cluster_name"]].merge(
                    profiles, on=["cluster", "cluster_name"], validate="1:1")
                st.dataframe(matched[["cluster_name", "active_days", "sessions_per_active_day", "unique_stations"]],
                             hide_index=True, column_config={"cluster_name": "Группа", "active_days": "Дни",
                             "sessions_per_active_day": "Сессии за день", "unique_stations": "Станции"})
else:
    st.info("Доступна только сводка. Для поиска добавьте dashboard/data/processed/user_clusters.parquet.")
