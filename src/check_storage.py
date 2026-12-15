
from botocore.exceptions import ClientError, BotoCoreError

from src.storage import check_bucket, BUCKET_NAME


def main():
    print("Проверка подключения к Filebase...")

    try:
        check_bucket()

        print("Подключение успешно!")
        print(f"Bucket: {BUCKET_NAME}")
        print("Статус: доступен")

    except ClientError as error:
        print("Ошибка Filebase:")
        print(error.response["Error"]["Code"])
        print(error.response["Error"]["Message"])

    except (BotoCoreError, RuntimeError) as error:
        print("Ошибка подключения:")
        print(error)


if __name__ == "__main__":
    main()