
from pathlib import Path

from src.storage import upload_file, list_files

FILES = {
    "data/raw/mall_customers.csv": "datasets/mall_customers.csv",
    "models/centroids.csv": "models/centroids.csv",
    "models/kmeans_model.pkl": "models/kmeans_model.pkl",
    "models/scaler.pkl": "models/scaler.pkl"
}


def main():
    print("=" * 55)
    print("ЗАГРУЗКА ФАЙЛОВ В FILEBASE")
    print("=" * 55)

    for local_path, object_name in FILES.items():
        path = Path(local_path)

        if not path.exists():
            print(f"Файл не найден: {path}")
            continue

        upload_file(path, object_name)
        print(f"Загружен: {object_name}")

    print("\nСодержимое облачного хранилища:")

    for item in list_files():
        print(
            f"{item['Key']} — "
            f"{item['Size']} байт"
        )


if __name__ == "__main__":
    main()