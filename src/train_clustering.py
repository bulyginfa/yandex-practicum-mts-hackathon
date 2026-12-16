
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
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


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
REPORT_DIR = ROOT / "reports" / "user_clustering"
FIGURE_DIR = REPORT_DIR / "figures"

RANDOM_STATE = 42

FEATURE_COLUMNS = [
    "active_days",
    "sessions_per_active_day",
    "mean_duration_min",
    "median_duration_min",
    "unique_stations",
    "station_change_ratio",
    "mean_transition_km",
    "night_session_ratio",
    "weekend_session_ratio",
]

LOG_COLUMNS = [
    "active_days",
    "sessions_per_active_day",
    "mean_duration_min",
    "median_duration_min",
    "unique_stations",
    "mean_transition_km",
]

RATIO_COLUMNS = [
    "station_change_ratio",
    "night_session_ratio",
    "weekend_session_ratio",
]


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Загрузка признаков пользователей...")

    df = pd.read_parquet(
        DATA_DIR / "user_features.parquet"
    )

    print(f"Всего пользователей: {len(df)}")

    assert df["user_id"].is_unique

    # Оставляем пользователей с полным набором признаков
    valid_mask = np.isfinite(
        df[FEATURE_COLUMNS].to_numpy(dtype=float)
    ).all(axis=1)

    train_df = df.loc[valid_mask].copy()

    print(
        f"Пользователей для обучения: {len(train_df)}"
    )
    print(
        f"Исключено из обучения: "
        f"{len(df) - len(train_df)}"
    )

    X = train_df[FEATURE_COLUMNS].copy()

    if (X[LOG_COLUMNS] < 0).any().any():
        raise ValueError(
            "Обнаружены отрицательные значения"
        )

    print("\n2. Предобработка признаков...")

    # Логарифмирование асимметричных признаков
    transformer = ColumnTransformer(
        transformers=[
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
        ]
    )

    # Общий пайплайн предобработки
    preprocessor = Pipeline([
        ("transform", transformer),
        ("scaler", StandardScaler()),
    ])

    X_scaled = preprocessor.fit_transform(X)

    assert np.isfinite(X_scaled).all()

    print(
        f"Размер матрицы признаков: "
        f"{X_scaled.shape}"
    )

    print("\n3. Обучение K-Means...")

    results = []

    for k in range(2, 11):

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=20,
        )

        labels = model.fit_predict(X_scaled)

        silhouette = silhouette_score(
            X_scaled,
            labels,
            sample_size=min(3000, len(X_scaled)),
            random_state=RANDOM_STATE,
        )

        davies_bouldin = davies_bouldin_score(
            X_scaled, labels
        )

        calinski_harabasz = calinski_harabasz_score(
            X_scaled, labels
        )

        cluster_sizes = np.bincount(labels)

        results.append({
            "algorithm": "KMeans",
            "n_clusters": k,
            "silhouette": silhouette,
            "davies_bouldin": davies_bouldin,
            "calinski_harabasz": calinski_harabasz,
            "inertia": model.inertia_,
            "min_cluster_size": int(
                cluster_sizes.min()
            ),
            "max_cluster_size": int(
                cluster_sizes.max()
            ),
        })

        print(
            f"k={k:2d} | "
            f"Silhouette={silhouette:.4f} | "
            f"DB={davies_bouldin:.4f} | "
            f"CH={calinski_harabasz:.2f} | "
            f"Min cluster={cluster_sizes.min()}"
        )

    metrics = pd.DataFrame(results)

    print("\n4. Сравнение результатов...")

    best = metrics.loc[
        metrics["silhouette"].idxmax()
    ]

    print(
        metrics.round(4).to_string(index=False)
    )

    print(
        "\nПредварительно лучшее количество кластеров "
        "по Silhouette Score:"
    )

    print(f"k = {int(best['n_clusters'])}")
    print(
        f"Silhouette = {best['silhouette']:.4f}"
    )

    print("\n5. Построение графиков...")

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        metrics["n_clusters"],
        metrics["inertia"],
        marker="o",
    )

    ax.set_title("K-Means: Elbow Method")
    ax.set_xlabel("Number of clusters")
    ax.set_ylabel("Inertia")
    ax.set_xticks(range(2, 11))
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "kmeans_elbow.png",
        dpi=150,
    )
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.plot(
        metrics["n_clusters"],
        metrics["silhouette"],
        marker="o",
    )

    ax.set_title("K-Means: Silhouette Score")
    ax.set_xlabel("Number of clusters")
    ax.set_ylabel("Silhouette Score")
    ax.set_xticks(range(2, 11))
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        FIGURE_DIR / "kmeans_silhouette.png",
        dpi=150,
    )
    plt.close(fig)

    print("\n6. Сохранение метрик...")

    metrics.to_csv(
        REPORT_DIR / "kmeans_metrics.csv",
        index=False,
    )

    print("\nГотово!")
    print("Сохранено:")
    print("  kmeans_metrics.csv")
    print("  kmeans_elbow.png")
    print("  kmeans_silhouette.png")


if __name__ == "__main__":
    main()