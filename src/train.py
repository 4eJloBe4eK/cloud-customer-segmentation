
import pandas as pd
import joblib

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

DATA_PATH = Path("data/processed/customers_scaled.csv")
MODEL_PATH = Path("models/kmeans_model.pkl")
CENTROIDS_PATH = Path("models/centroids.csv")

N_CLUSTERS = 5
RANDOM_STATE = 42


def main():
    df = pd.read_csv(DATA_PATH)

    model = KMeans(
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_STATE,
        n_init=10
    )

    labels = model.fit_predict(df)

    score = silhouette_score(df, labels)

    # Сохраняем модель
    joblib.dump(model, MODEL_PATH)

    # Сохраняем центроиды
    centroids = pd.DataFrame(
        model.cluster_centers_,
        columns=df.columns
    )
    centroids.to_csv(CENTROIDS_PATH, index=False)

    print("=" * 50)
    print("ОБУЧЕНИЕ МОДЕЛИ ЗАВЕРШЕНО")
    print("=" * 50)

    print(f"Количество кластеров: {N_CLUSTERS}")
    print(f"Silhouette Score: {score:.4f}")

    print("\nРазмеры кластеров:")
    print(pd.Series(labels).value_counts().sort_index())

    print("\nЦентроиды кластеров:")
    print(centroids)

    print(f"\nМодель сохранена: {MODEL_PATH}")
    print(f"Центроиды сохранены: {CENTROIDS_PATH}")


if __name__ == "__main__":
    main()