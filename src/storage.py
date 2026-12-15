
import os

import boto3
from dotenv import load_dotenv
from botocore.config import Config

load_dotenv()

BUCKET_NAME = os.getenv("S3_BUCKET")

s3_client = boto3.client(
    "s3",
    endpoint_url=os.getenv("S3_ENDPOINT"),
    region_name=os.getenv("S3_REGION", "auto"),
    aws_access_key_id=os.getenv("S3_ACCESS_KEY"),
    aws_secret_access_key=os.getenv("S3_SECRET_KEY"),
    config=Config(
        signature_version="s3v4",
        retries={"max_attempts": 5, "mode": "standard"}
    )
)


def check_bucket():
    if not all([
        BUCKET_NAME,
        os.getenv("S3_ACCESS_KEY"),
        os.getenv("S3_SECRET_KEY")
    ]):
        raise RuntimeError("Не заданы настройки S3 в .env")

    s3_client.head_bucket(Bucket=BUCKET_NAME)
    return True


def upload_file(local_path, object_name):
    check_bucket()
    s3_client.upload_file(str(local_path), BUCKET_NAME, object_name)
    return object_name


def download_file(object_name, local_path):
    check_bucket()

    local_path = str(local_path)
    os.makedirs(os.path.dirname(local_path), exist_ok=True)

    s3_client.download_file(
        BUCKET_NAME,
        object_name,
        local_path
    )

    return local_path


def list_files():
    check_bucket()

    response = s3_client.list_objects_v2(Bucket=BUCKET_NAME)
    return response.get("Contents", [])