from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)


def sync_models_from_s3() -> None:
    bucket = os.getenv("S3_MODELS_BUCKET", "").strip()
    prefix = os.getenv("S3_MODELS_PREFIX", "models/artifacts/").strip()
    local_dir = Path("models/artifacts")
    local_dir.mkdir(parents=True, exist_ok=True)

    if not bucket:
        logger.info("S3_MODELS_BUCKET not set; using local models/artifacts.")
        return

    import boto3
    from botocore.config import Config

    s3 = boto3.client(
        "s3",
        region_name=os.getenv("AWS_REGION", "ap-south-2"),
        endpoint_url=os.getenv("AWS_ENDPOINT_URL") or None,
        config=Config(
            request_checksum_calculation="when_required",
            response_checksum_validation="when_required",
        ),
    )
    resp = s3.list_objects_v2(Bucket=bucket, Prefix=prefix)
    for obj in resp.get("Contents", []):
        key = obj["Key"]
        filename = Path(key).name
        if not filename:
            continue
        dest = local_dir / filename
        if not dest.exists():
            logger.info("Downloading s3://%s/%s -> %s", bucket, key, dest)
            s3.download_file(bucket, key, str(dest))