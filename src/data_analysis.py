
import pandas as pd
from pathlib import Path

DATA_PATH = Path("data/raw/mall_customers.csv")


def main():
    df = pd.read_csv(DATA_PATH)

    print("=" * 60)
    print("ПЕРВИЧНЫЙ АНАЛИЗ ДАННЫХ")
    print("=" * 60)

    print("\nПервые 5 записей:")
    print(df.head())

    print("\nРазмер набора данных:")
    print(f"Строк: {df.shape[0]}")
    print(f"Столбцов: {df.shape[1]}")

    print("\nНазвания и типы столбцов:")
    print(df.dtypes)

    print("\nПропущенные значения:")
    print(df.isnull().sum())

    print("\nСтатистическое описание:")
    print(df.describe(include="all"))

    print("\nКоличество дубликатов:")
    print(df.duplicated().sum())


if __name__ == "__main__":
    main()