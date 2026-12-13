
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import (
    KMeans,
    AgglomerativeClustering,
)
from sklearn.mixture import GaussianMixture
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


def evaluate_model(X, labels, algorithm, k):
    cluster_sizes = np.bincount(labels)

    return {
        "algorithm": algorithm,
        "n_clusters": k,
        "silhouette": silhouette_score(
            X,
            labels,
            sample_size=min(3000, len(X)),
            random_state=RANDOM_STATE,
        ),
        "davies_bouldin": davies_bouldin_score(
            X, labels
        ),
        "calinski_harabasz": calinski_harabasz_score(
            X, labels
        ),
        "min_cluster_size": int(
            cluster_sizes.min()
        ),
        "max_cluster_size": int(
            cluster_sizes.max()
        ),
    }


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Загрузка данных...")

    df = pd.read_parquet(
        DATA_DIR / "user_features.parquet"
    )

    valid_mask = np.isfinite(
        df[FEATURE_COLUMNS].to_numpy(dtype=float)
    ).all(axis=1)

    train_df = df.loc[valid_mask].copy()
    X = train_df[FEATURE_COLUMNS]

    print(f"Всего пользователей: {len(df)}")
    print(f"Для сравнения: {len(train_df)}")

    print("\n2. Предобработка признаков...")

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

    preprocessor = Pipeline([
        ("transform", transformer),
        ("scaler", StandardScaler()),
    ])

    X_scaled = preprocessor.fit_transform(X)

    assert np.isfinite(X_scaled).all()

    print(f"Размер матрицы: {X_scaled.shape}")

    results = []

    print("\n3. Сравнение алгоритмов...")

    # Повторно используем результаты K-Means
    kmeans_metrics = pd.read_csv(
        REPORT_DIR / "kmeans_metrics.csv"
    )

    metric_columns = [
        "algorithm",
        "n_clusters",
        "silhouette",
        "davies_bouldin",
        "calinski_harabasz",
        "min_cluster_size",
        "max_cluster_size",
    ]

    results.extend(
        kmeans_metrics[metric_columns]
        .to_dict("records")
    )

    # Проверяем иерархическую кластеризацию
    print("\nAgglomerative Clustering...")

    for k in range(2, 11):
        model = AgglomerativeClustering(
            n_clusters=k,
            linkage="ward",
        )

        labels = model.fit_predict(X_scaled)

        metrics = evaluate_model(
            X_scaled,
            labels,
            "Agglomerative",
            k,
        )

        results.append(metrics)

        print(
            f"k={k:2d} | "
            f"Silhouette={metrics['silhouette']:.4f} | "
            f"DB={metrics['davies_bouldin']:.4f}"
        )

    # Проверяем вероятностную кластеризацию
    print("\nGaussian Mixture Model...")

    for k in range(2, 11):
        model = GaussianMixture(
            n_components=k,
            covariance_type="full",
            random_state=RANDOM_STATE,
            n_init=3,
            max_iter=300,
            reg_covar=1e-6,
        )

        labels = model.fit_predict(X_scaled)

        if not model.converged_:
            print(f"k={k}: модель не сошлась")
            continue

        if np.unique(labels).size != k:
            print(f"k={k}: получены пустые кластеры")
            continue

        metrics = evaluate_model(
            X_scaled,
            labels,
            "GMM",
            k,
        )

        results.append(metrics)

        print(
            f"k={k:2d} | "
            f"Silhouette={metrics['silhouette']:.4f} | "
            f"DB={metrics['davies_bouldin']:.4f}"
        )

    metrics_df = pd.DataFrame(results)

    metrics_df = metrics_df.sort_values(
        "silhouette",
        ascending=False,
    )

    print("\n4. Лучшие результаты:")

    print(
        metrics_df.head(10)
        .round(4)
        .to_string(index=False)
    )

    print("\nЛучший вариант каждого алгоритма:")

    best_per_algorithm = (
        metrics_df
        .drop_duplicates("algorithm")
        .reset_index(drop=True)
    )

    print(
        best_per_algorithm
        .round(4)
        .to_string(index=False)
    )

    metrics_df.to_csv(
        REPORT_DIR / "clustering_comparison.csv",
        index=False,
    )

    best_per_algorithm.to_csv(
        REPORT_DIR / "best_algorithms.csv",
        index=False,
    )

    print("\n5. Визуализация сравнения...")

    for metric, title, filename in [
        (
            "silhouette",
            "Silhouette Score (higher is better)",
            "comparison_silhouette.png",
        ),
        (
            "davies_bouldin",
            "Davies-Bouldin Index (lower is better)",
            "comparison_davies_bouldin.png",
        ),
        (
            "calinski_harabasz",
            "Calinski-Harabasz Index (higher is better)",
            "comparison_calinski_harabasz.png",
        ),
    ]:
        fig, ax = plt.subplots(figsize=(9, 5))

        for algorithm, group in metrics_df.groupby(
            "algorithm"
        ):
            group = group.sort_values("n_clusters")

            ax.plot(
                group["n_clusters"],
                group[metric],
                marker="o",
                label=algorithm,
            )

        ax.set_title(title)
        ax.set_xlabel("Number of clusters")
        ax.set_ylabel(metric)
        ax.set_xticks(range(2, 11))
        ax.legend()
        ax.grid(alpha=0.3)

        fig.tight_layout()
        fig.savefig(
            FIGURE_DIR / filename,
            dpi=150,
        )
        plt.close(fig)

    print("\nГотово!")
    print("Сохранено:")
    print("  clustering_comparison.csv")
    print("  best_algorithms.csv")
    print("  comparison_silhouette.png")
    print("  comparison_davies_bouldin.png")
    print("  comparison_calinski_harabasz.png")


if __name__ == "__main__":
    main()
