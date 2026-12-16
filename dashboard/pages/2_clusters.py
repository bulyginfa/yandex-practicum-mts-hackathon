import json
from pathlib import Path

import pandas as pd
import streamlit as st

root = Path(__file__).resolve().parents[1]
report = root / "reports/user_clustering"
metrics = json.loads((report / "clustering_final_metrics.json").read_text(encoding="utf-8"))
profiles = pd.read_csv(report / "cluster_profiles_median.csv")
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
st.caption("Медианы пользовательских показателей внутри каждого кластера.")
table = profiles.set_index("cluster_name")
table.index.name = "Группа"
st.dataframe(table[["active_days", "sessions_per_active_day", "unique_stations"]].rename(columns={
    "active_days": "Активных дней", "sessions_per_active_day": "Сессий за активный день",
    "unique_stations": "Посещённых станций",
}).round(2))
st.image(str(report / "figures/clusters_pca.png"))
st.caption(f"Коэффициент силуэта {metrics['silhouette']:.2f} указывает на умеренную разделимость групп. На графике две главные компоненты объясняют {metrics['pca_explained_variance']:.1%} вариации признаков.")

source = root / "data/processed/user_clusters.parquet"
if source.is_file():
    with st.expander("Найти группу пользователя"):
        user_id = st.text_input("Идентификатор пользователя")
        if user_id:
            users = pd.read_parquet(source, columns=["user_id", "cluster", "cluster_name"])
            found = users.loc[users.user_id.astype(str) == user_id.strip()]
            if found.empty:
                st.info("Пользователь отсутствует в выгрузке.")
            elif not found.cluster.astype(str).map(names).equals(found.cluster_name):
                st.error("Назначения и профили расходятся. Обновите user_clusters.parquet.")
            else:
                st.dataframe(found, hide_index=True)
else:
    st.info("Доступна только сводка. Для поиска добавьте dashboard/data/processed/user_clusters.parquet.")
