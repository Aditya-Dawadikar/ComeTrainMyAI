"""S3 helpers for uploading/downloading model and dataset artifacts.

Configuration via environment variables:
    S3_BUCKET_NAME  (required for any operation in this module)
    AWS_REGION      (optional, default: us-east-1)
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _require_bucket() -> str:
    bucket = os.environ.get("S3_BUCKET_NAME")
    if not bucket:
        raise RuntimeError("S3_BUCKET_NAME environment variable is not set")
    return bucket


def _client():
    import boto3

    return boto3.client("s3", region_name=os.environ.get("AWS_REGION", "us-east-1"))


def _parse_s3_uri(s3_uri: str) -> tuple[str, str]:
    if not s3_uri.startswith("s3://"):
        raise ValueError(f"not an s3 uri: {s3_uri}")
    bucket, _, key = s3_uri[len("s3://"):].partition("/")
    return bucket, key


def model_s3_uri(version: str) -> str:
    return f"s3://{_require_bucket()}/models/model_{version}/"


def dataset_s3_uri(version: str) -> str:
    return f"s3://{_require_bucket()}/datasets/dataset_{version}/"


def upload_directory(local_dir, s3_uri: str) -> None:
    bucket, prefix = _parse_s3_uri(s3_uri)
    prefix = prefix.rstrip("/")
    client = _client()
    local_dir = Path(local_dir)
    for path in sorted(local_dir.rglob("*")):
        if path.is_file():
            relative = path.relative_to(local_dir).as_posix()
            key = f"{prefix}/{relative}" if prefix else relative
            client.upload_file(str(path), bucket, key)


def download_directory(s3_uri: str, local_dir) -> None:
    bucket, prefix = _parse_s3_uri(s3_uri)
    client = _client()
    local_dir = Path(local_dir)
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            relative = key[len(prefix):].lstrip("/")
            if not relative:
                continue
            target = local_dir / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            client.download_file(bucket, key, str(target))
