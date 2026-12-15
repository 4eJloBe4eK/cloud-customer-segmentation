
import pandas as pd
import joblib

from pathlib import Path

DATA_PATH = Path("data/raw/mall_customers.csv")
MODEL_PATH = Path("models/kmeans_model.pkl")
SCALER_PATH = Path("models/scaler.pkl")

FEATURES = [
    "Annual Income (k$)",
    "Spending Score (1-100)"
]


def main():
    df = pd.read_csv(DATA_PATH)

    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    # Масштабируем исходные признаки
    X = pd.DataFrame(
    scaler.transform(df[FEATURES]),
    columns=FEATURES
    )

    df["Cluster"] = model.predict(X)

    print("=" * 65)
    print("АНАЛИЗ СЕГМЕНТОВ КЛИЕНТОВ")
    print("=" * 65)

    # Средние характеристики каждого сегмента
    summary = df.groupby("Cluster").agg(
        Customers=("CustomerID", "count"),
        Average_Age=("Age", "mean"),
        Average_Income=("Annual Income (k$)", "mean"),
        Average_Spending=("Spending Score (1-100)", "mean")
    ).round(2)

    print("\nХарактеристики сегментов:")
    print(summary.to_string())

    print("\nРаспределение по полу:")
    print(pd.crosstab(df["Cluster"], df["Genre"]))

    print("\nДоля каждого сегмента:")
    print(
        (df["Cluster"].value_counts(normalize=True)
         .sort_index() * 100).round(2)
    )

    # Сохраняем результаты
    output_path = Path("data/processed/customers_with_clusters.csv")
    df.to_csv(output_path, index=False)

    print(f"\nРезультаты сохранены: {output_path}")


if __name__ == "__main__":
    main()