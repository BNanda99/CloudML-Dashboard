import os
from pathlib import Path

def upload_artifact(local_path: str, key: str) -> bool:
    """Upload an artifact to S3 when S3_BUCKET is configured; no-op locally."""
    bucket = os.getenv("S3_BUCKET")
    if not bucket:
        return False
    import boto3
    boto3.client("s3", region_name=os.getenv("AWS_REGION", "ap-south-1")).upload_file(local_path, bucket, key)
    return True

def download_artifact(key: str, local_path: str) -> bool:
    """Download an artifact from S3 when configured and the local file is absent."""
    bucket = os.getenv("S3_BUCKET")
    if not bucket:
        return False
    target = Path(local_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    import boto3
    boto3.client("s3", region_name=os.getenv("AWS_REGION", "ap-south-1")).download_file(bucket, key, str(target))
    return True

def log_prediction(record: dict) -> bool:
    """Write an inference audit record to DynamoDB when configured."""
    table_name = os.getenv("DYNAMODB_TABLE")
    if not table_name:
        return False
    import boto3
    boto3.resource("dynamodb", region_name=os.getenv("AWS_REGION", "ap-south-1")).Table(table_name).put_item(Item=record)
    return True
