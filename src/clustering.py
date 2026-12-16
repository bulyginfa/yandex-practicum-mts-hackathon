
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import sklearn

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    StandardScaler,
    FunctionTransformer,
)
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

if __package__:
    from .train_clustering import (
        FEATURE_COLUMNS,
        LOG_COLUMNS,
        RATIO_COLUMNS,
        RANDOM_STATE,
    )
else:
    from train_clustering import (
        FEATURE_COLUMNS,
        LOG_COLUMNS,
        RATIO_COLUMNS,
        RANDOM_STATE,
    )


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "user_clustering"
FIGURE_DIR = REPORT_DIR / "figures"
MODEL_DIR = ROOT / "models" / "user_clustering"

MODEL_PATH = MODEL_DIR / "clustering_model.joblib"
N_CLUSTERS = 2


def names_by_activity(active_days, labels):
    """Определяем названия по медианам активных дней обучающей выборки."""
    medians = active_days.groupby(labels).median().sort_values()
    if len(medians) != N_CLUSTERS or medians.iloc[0] == medians.iloc[1]:
        raise ValueError("Для названий групп нужны две различные медианы активных дней")
    return {
        -1: "Недостаточно данных",
        int(medians.index[0]): "Низкая активность",
        int(medians.index[1]): "Высокая активность",
    }


def create_pipeline():
    """Создание пайплайна кластеризации."""

    transformer = ColumnTransformer([
        (
            "log",
            FunctionTransformer(np.log1p),
            LOG_COLUMNS,
        ),
        (
            "ratios",
            "passthrough",
            RATIO_COLUMNS,
        ),
    ])

    return Pipeline([
        ("transform", transformer),
        ("scaler", StandardScaler()),
        (
            "model",
            KMeans(
                n_clusters=N_CLUSTERS,
                random_state=RANDOM_STATE,
                n_init=20,
            ),
        ),
    ])


def get_valid_mask(df):
    """Проверка наличия корректных признаков."""

    X = df[FEATURE_COLUMNS]

    finite_mask = np.isfinite(
        X.to_numpy(dtype=float)
    ).all(axis=1)

    positive_mask = (
        X[LOG_COLUMNS] >= 0
    ).all(axis=1)

    ratio_mask = (
        (X[RATIO_COLUMNS] >= 0)
        & (X[RATIO_COLUMNS] <= 1)
    ).all(axis=1)

    return (
        finite_mask
        & positive_mask.to_numpy()
        & ratio_mask.to_numpy()
    )


def predict_clusters(df, model_path=MODEL_PATH):
    """Определение кластеров для пользователей."""

    model = joblib.load(model_path)

    result = df[["user_id"]].copy()

    result["cluster"] = -1

    valid_mask = get_valid_mask(df)

    if valid_mask.any():
        result.loc[valid_mask, "cluster"] = (
            model.predict(
                df.loc[valid_mask, FEATURE_COLUMNS]
            )
        )

    result["cluster_status"] = np.where(
        result["cluster"] == -1,
        "insufficient_data",
        "assigned",
    )

    result["cluster_name"] = (
        result["cluster"].map(model.cluster_names_)
    )

    return result


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Загрузка признаков...")

    df = pd.read_parquet(
        DATA_DIR / "user_features.parquet"
    )

    assert df["user_id"].is_unique

    valid_mask = get_valid_mask(df)

    train_df = df.loc[valid_mask].copy()

    X = train_df[FEATURE_COLUMNS].copy()

    print(f"Всего пользователей: {len(df)}")
    print(f"Для кластеризации: {len(X)}")
    print(f"Недостаточно данных: {len(df) - len(X)}")

    print("\n2. Обучение итоговой модели...")

    pipeline = create_pipeline()
    pipeline.fit(X)

    labels = pipeline.predict(X)

    pipeline.cluster_names_ = names_by_activity(X["active_days"], labels)

    X_scaled = pipeline[:-1].transform(X)

    train_df["cluster"] = labels

    metrics = {
        "algorithm": "KMeans",
        "n_clusters": N_CLUSTERS,
        "cluster_names": pipeline.cluster_names_,
        "random_state": RANDOM_STATE,
        "total_users": len(df),
        "clustered_users": len(train_df),
        "unassigned_users": len(df) - len(train_df),
        "coverage": len(train_df) / len(df),
        "silhouette": float(
            silhouette_score(
                X_scaled,
                labels,
                sample_size=min(3000, len(X_scaled)),
                random_state=RANDOM_STATE,
            )
        ),
        "davies_bouldin": float(
            davies_bouldin_score(X_scaled, labels)
        ),
        "calinski_harabasz": float(
            calinski_harabasz_score(X_scaled, labels)
        ),
        "feature_columns": FEATURE_COLUMNS,
        "sklearn_version": sklearn.__version__,
    }

    print(json.dumps(metrics, indent=4))

    print("\n3. Сохранение модели...")

    joblib.dump(pipeline, MODEL_PATH)

    # Проверяем воспроизводимость после загрузки
    loaded_model = joblib.load(MODEL_PATH)

    restored_labels = loaded_model.predict(X)

    np.testing.assert_array_equal(
        labels,
        restored_labels,
    )

    print("Проверка сохраненной модели: OK")

    print("\n4. Формирование итоговой таблицы...")

    predictions = predict_clusters(df)

    assert len(predictions) == len(df)
    assert predictions["user_id"].is_unique

    np.testing.assert_array_equal(
        predictions.loc[
            valid_mask, "cluster"
        ].to_numpy(),
        labels,
    )

    assert (
        predictions.loc[
            ~valid_mask, "cluster"
        ] == -1
    ).all()

    predictions.to_parquet(
        DATA_DIR / "user_clusters.parquet",
        index=False,
    )

    print("\nКоличество пользователей по группам:")

    print(
        predictions["cluster"]
        .value_counts()
        .sort_index()
    )

    print("\n5. Формирование профилей кластеров...")

    profile_mean = (
        train_df.groupby("cluster")[FEATURE_COLUMNS]
        .mean()
    )

    profile_median = (
        train_df.groupby("cluster")[FEATURE_COLUMNS]
        .median()
    )

    cluster_sizes = (
        train_df.groupby("cluster")
        .size()
        .rename("users")
    )

    profile_mean.insert(
        0, "users", cluster_sizes
    )

    profile_median.insert(
        0, "users", cluster_sizes
    )

    for profile in (profile_mean, profile_median):
        profile.insert(0, "cluster_name", profile.index.map(pipeline.cluster_names_))

    profile_mean.to_csv(
        REPORT_DIR / "cluster_profiles_mean.csv"
    )

    profile_median.to_csv(
        REPORT_DIR / "cluster_profiles_median.csv"
    )

    print("\nСредние характеристики кластеров:")
    print(profile_mean.round(4).T.to_string())

    print("\nМедианные характеристики кластеров:")
    print(profile_median.round(4).T.to_string())

    print("\n6. PCA-визуализация...")

    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    explained_variance = (
        pca.explained_variance_ratio_.sum()
    )

    metrics["pca_explained_variance"] = float(
        explained_variance
    )

    print(
        f"PCA explained variance: "
        f"{explained_variance:.2%}"
    )

    fig, ax = plt.subplots(figsize=(10, 7))

    for cluster in sorted(np.unique(labels)):
        mask = labels == cluster

        ax.scatter(
            X_pca[mask, 0],
            X_pca[mask, 1],
            s=12,
            alpha=0.35,
            label=f"Cluster {cluster}",
        )

    ax.set_title("User Clustering: PCA Projection")
    ax.set_xlabel(
        f"PC1 ({pca.explained_variance_ratio_[0]:.1%})"
    )
    ax.set_ylabel(
        f"PC2 ({pca.explained_variance_ratio_[1]:.1%})"
    )
    ax.legend()
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "clusters_pca.png",
        dpi=180,
    )
    plt.close(fig)

    print("\n7. Размеры кластеров...")

    sizes = (
        predictions["cluster"]
        .value_counts()
        .sort_index()
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    names = [
        "Insufficient data" if c == -1
        else f"Cluster {c}"
        for c in sizes.index
    ]

    bars = ax.bar(names, sizes.values)

    ax.bar_label(
        bars,
        labels=[
            f"{count:,}\n({count / len(df):.1%})"
            for count in sizes.values
        ],
        padding=4,
    )

    ax.set_ylim(0, sizes.max() * 1.2)
    ax.set_title("User Distribution by Cluster")
    ax.set_ylabel("Number of users")

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "cluster_sizes.png",
        dpi=180,
    )
    plt.close(fig)

    print("\n8. Heatmap профилей кластеров...")

    transformed_columns = (
        LOG_COLUMNS + RATIO_COLUMNS
    )

    standardized_df = pd.DataFrame(
        X_scaled,
        columns=transformed_columns,
    )

    standardized_df["cluster"] = labels

    heatmap_data = (
        standardized_df
        .groupby("cluster")
        .mean()
    )

    fig, ax = plt.subplots(figsize=(13, 4))

    sns.heatmap(
        heatmap_data,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        ax=ax,
    )

    ax.set_title(
        "Cluster Profiles: Standardized Features"
    )
    ax.set_xlabel("Feature")
    ax.set_ylabel("Cluster")

    plt.xticks(rotation=40, ha="right")

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "cluster_heatmap.png",
        dpi=180,
    )
    plt.close(fig)

    print("\n9. Сравнение ключевых характеристик...")

    selected_features = [
        "active_days",
        "sessions_per_active_day",
        "mean_duration_min",
        "unique_stations",
        "station_change_ratio",
        "mean_transition_km",
    ]

    fig, axes = plt.subplots(
        2, 3, figsize=(15, 9)
    )

    for feature, ax in zip(
        selected_features, axes.ravel()
    ):
        sns.boxplot(
            data=train_df,
            x="cluster",
            y=feature,
            showfliers=False,
            ax=ax,
        )

        ax.set_title(feature)

    fig.suptitle(
        "Behavioral Differences Between Clusters"
    )

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "cluster_feature_boxplots.png",
        dpi=180,
    )
    plt.close(fig)

    print("\n10. Сохранение итоговых метрик...")

    with open(
        REPORT_DIR / "clustering_final_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics,
            file,
            ensure_ascii=False,
            indent=4,
        )

    print("\nГотово!")
    print("Сохранено:")
    print("  clustering_model.joblib")
    print("  user_clusters.parquet")
    print("  cluster_profiles_mean.csv")
    print("  cluster_profiles_median.csv")
    print("  clustering_final_metrics.json")
    print("  clusters_pca.png")
    print("  cluster_sizes.png")
    print("  cluster_heatmap.png")
    print("  cluster_feature_boxplots.png")


if __name__ == "__main__":
    main()