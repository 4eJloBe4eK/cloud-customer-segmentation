
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from pathlib import Path

DATA_PATH = Path("data/processed/customers_scaled.csv")
MODEL_PATH = Path("models/kmeans_model.pkl")
OUTPUT_PATH = Path("models/customer_segments.png")


def main():
    df = pd.read_csv(DATA_PATH)
    model = joblib.load(MODEL_PATH)

    labels = model.predict(df)

    plt.figure(figsize=(11, 7))

    plt.scatter(
        df.iloc[:, 0],
        df.iloc[:, 1],
        c=labels,
        cmap="viridis",
        s=55,
        alpha=0.75
    )

    centroids = model.cluster_centers_

    plt.scatter(
        centroids[:, 0],
        centroids[:, 1],
        marker="X",
        s=250,
        c="red",
        edgecolors="black",
        label="Центроиды"
    )

    plt.title("Сегментация клиентов методом K-Means")
    plt.xlabel("Годовой доход (масштабированный)")
    plt.ylabel("Потребительская активность (масштабированная)")
    plt.legend()
    plt.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig(OUTPUT_PATH, dpi=150)

    print(f"График сохранён: {OUTPUT_PATH}")

    plt.show()


if __name__ == "__main__":
    main()