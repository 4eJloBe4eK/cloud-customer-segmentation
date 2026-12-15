
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

DATA_PATH = Path("data/processed/customers_scaled.csv")
OUTPUT_PATH = Path("models/cluster_selection.png")

def main():
    df = pd.read_csv(DATA_PATH)

    inertias = []
    silhouette_scores = []
    k_values = range(2, 11)

    for k in k_values:
        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10
        )

        labels = model.fit_predict(df)

        inertias.append(model.inertia_)
        silhouette_scores.append(
            silhouette_score(df, labels)
        )

        print(
            f"K={k}: "
            f"Inertia={model.inertia_:.2f}, "
            f"Silhouette={silhouette_scores[-1]:.4f}"
        )

    # Построение графиков
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(
        list(k_values),
        inertias,
        marker="o"
    )
    axes[0].set_title("Метод локтя")
    axes[0].set_xlabel("Количество кластеров")
    axes[0].set_ylabel("Inertia")
    axes[0].grid(True)

    axes[1].plot(
        list(k_values),
        silhouette_scores,
        marker="o"
    )
    axes[1].set_title("Коэффициент силуэта")
    axes[1].set_xlabel("Количество кластеров")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=150)
    plt.show()

    print(f"\nГрафик сохранён: {OUTPUT_PATH}")

    best_k = list(k_values)[silhouette_scores.index(max(silhouette_scores))]
    print(f"\nЛучшее K по Silhouette Score: {best_k}")
    print(f"Лучший Silhouette Score: {max(silhouette_scores):.4f}")


if __name__ == "__main__":
    main()