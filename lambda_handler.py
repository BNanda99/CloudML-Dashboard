"""AWS Lambda adapter entry points for API Gateway and EventBridge 2-minute DataOps schedules."""
import os

os.environ.setdefault("ENABLE_DATAOPS_SCHEDULER", "false")

from mangum import Mangum
from api.main import app
from src.pipeline import run_pipeline

handler = Mangum(app)


def pipeline_handler(event, context):
    """Scheduled EventBridge Lambda handler to execute DataOps preprocessing, EDA, and logging."""
    result = run_pipeline(trigger="aws_eventbridge_2min")
    return {
        "statusCode": 200,
        "run_id": result["run_id"],
        "duration_seconds": result["duration_seconds"],
        "roc_auc": result["metrics"]["roc_auc"],
    }
