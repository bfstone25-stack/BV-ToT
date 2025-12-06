import logging
from typing import Optional

import boto3
from botocore.client import Config

from common.config import settings

logger = logging.getLogger(__name__)


class S3Store:
    """S3-compatible helper for storing larger artifacts."""

    def __init__(self) -> None:
        self._client = boto3.client(
            "s3",
            endpoint_url=settings.S3_ENDPOINT,
            aws_access_key_id=settings.S3_ACCESS_KEY,
            aws_secret_access_key=settings.S3_SECRET_KEY,
            config=Config(signature_version="s3v4"),
        )
        self._bucket = settings.S3_BUCKET

    def upload_bytes(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> None:
        try:
            self._client.put_object(
                Bucket=self._bucket,
                Key=key,
                Body=data,
                ContentType=content_type,
            )
        except Exception as exc:
            logger.error("S3 upload failed for key=%s: %s", key, exc)

    def download_bytes(self, key: str) -> Optional[bytes]:
        try:
            obj = self._client.get_object(Bucket=self._bucket, Key=key)
            return obj["Body"].read()
        except Exception as exc:
            logger.error("S3 download failed for key=%s: %s", key, exc)
            return None
