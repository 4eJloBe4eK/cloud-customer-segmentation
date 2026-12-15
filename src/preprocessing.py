
import pandas as pd
import joblib

from pathlib import Path
from sklearn.preprocessing import StandardScaler

DATA_PATH = Path("data/raw/mall_customers.csv")
OUTPUT_PATH = Path("data/processed/customers_scaled.csv")
SCALER_PATH = Path("models/scaler.pkl")

FEATURES = [
    "Annual Income (k$)",
    "Spending Score (1-100)"
]


def main():
    df = pd.read_csv(DATA_PATH)

    X = df[FEATURES].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    scaled_df = pd.DataFrame(X_scaled, columns=FEATURES)
    scaled_df.to_csv(OUTPUT_PATH, index=False)

    # Сохраняем масштабировщик для последующего использования в API
    joblib.dump(scaler, SCALER_PATH)

    print("Предобработка завершена!")
    print(f"Количество клиентов: {len(scaled_df)}")
    print(f"Используемые признаки: {FEATURES}")
    print(f"Данные сохранены: {OUTPUT_PATH}")
    print(f"Масштабировщик сохранён: {SCALER_PATH}")


if __name__ == "__main__":
    main()