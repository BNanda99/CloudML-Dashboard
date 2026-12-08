from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import joblib
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from src.aws_storage import download_artifact, log_prediction
from src.data import DEFAULT_KAGGLE_DATASET, ensure_dataset, get_dataset_metadata, load_dataset
from src.eda import EDA_REPORT_PATH, run_eda
from src.logging_store import load_activity_logs
from src.model import predict_records
from src.pipeline import run_pipeline, validate_and_clean
from src.scheduler import scheduler

MODEL_PATH = os.getenv("MODEL_PATH", "artifacts/churn_pipeline.joblib")
METRICS_PATH = str(Path(MODEL_PATH).with_suffix(".metrics.json"))
PIPELINE_REPORT_PATH = Path("artifacts/pipeline_report.json")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.getenv("ENABLE_DATAOPS_SCHEDULER", "true").lower() == "true":
        scheduler.start()
    try:
        yield
    finally:
        scheduler.stop()


app = FastAPI(
    title="CloudML Customer Churn API",
    description="REST API for the CloudML data pipeline, DataOps automation, EDA, and customer churn prediction.",
    version="1.1.0",
    lifespan=lifespan,
)


class CustomerRecord(BaseModel):
    gender: str = "Female"
    SeniorCitizen: int = Field(0, ge=0, le=1)
    Partner: str = "Yes"
    Dependents: str = "No"
    tenure: int = Field(12, ge=0, le=100)
    PhoneService: str = "Yes"
    MultipleLines: str = "No"
    InternetService: str = "Fiber optic"
    OnlineSecurity: str = "No"
    OnlineBackup: str = "Yes"
    DeviceProtection: str = "No"
    TechSupport: str = "No"
    StreamingTV: str = "Yes"
    StreamingMovies: str = "Yes"
    Contract: str = "Month-to-month"
    PaperlessBilling: str = "Yes"
    PaymentMethod: str = "Electronic check"
    MonthlyCharges: float = Field(75.0, ge=0)
    TotalCharges: float = Field(900.0, ge=0)


class PredictionRequest(BaseModel):
    customers: list[CustomerRecord]


def get_model():
    if not Path(MODEL_PATH).exists():
        try:
            download_artifact("models/churn_pipeline.joblib", MODEL_PATH)
        except Exception:
            pass
    if not Path(MODEL_PATH).exists():
        raise HTTPException(
            status_code=503,
            detail="Model not trained or unavailable in S3. Run POST /api/v1/pipeline/run first.",
        )
    return joblib.load(MODEL_PATH)


@app.get("/")
def root():
    return {
        "application": "CloudML",
        "version": app.version,
        "description": "Cloud-native customer churn DataOps & ML prediction platform",
        "docs": "/docs",
        "openapi": "/openapi.json",
    }


@app.get("/api/v1/health")
def health():
    return {
        "status": "healthy",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "model_available": Path(MODEL_PATH).exists(),
        "scheduler_running": scheduler.running,
    }


@app.get("/api/v1/app/details")
def app_details():
    """Return high-level application details across ingestion, preprocessing, model, flow, and deployment."""
    dataset_meta = get_dataset_metadata()
    metrics = json.loads(Path(METRICS_PATH).read_text()) if Path(METRICS_PATH).exists() else None
    logs = load_activity_logs(limit=1)
    return {
        "application": {"name": "CloudML", "title": app.title, "version": app.version},
        "dataset": dataset_meta,
        "model": {
            "available": Path(MODEL_PATH).exists(),
            "algorithm": metrics.get("model") if metrics else "RandomForestClassifier",
            "roc_auc": metrics.get("roc_auc") if metrics else None,
            "accuracy": metrics.get("accuracy") if metrics else None,
        },
        "flow": {
            "name": "cloudml-customer-churn-pipeline",
            "schedule": scheduler.status()["schedule_expression"],
            "latest_run": logs[0] if logs else None,
        },
        "deployment": deployment_details(),
    }


@app.get("/api/v1/flow")
def flow_details():
    """Return DataOps workflow definition, 2-minute schedule state, and recent run history."""
    logs = load_activity_logs(limit=10)
    return {
        "flow_name": "cloudml-customer-churn-pipeline",
        "orchestrator": "Prefect / Built-in DataOps Scheduler",
        "automated_stages": [
            "1.2_data_ingestion (Kaggle: blastchar/telco-customer-churn)",
            "1.3_preprocessing (summary stats, dtypes, median imputation, IQR capping, MinMax normalization)",
            "model_training (RandomForestClassifier + MLflow logging)",
            "1.4_eda (Pearson/Spearman, Cramér's V, binning, encoding, feature importance)",
            "1.5_dataops_logging (JSONL + pipeline.log + Cloud dashboard)",
        ],
        "schedule": scheduler.status(),
        "recent_runs_count": len(logs),
        "latest_run": logs[0] if logs else None,
    }


@app.get("/api/v1/deployment")
def deployment_details():
    """Return deployment, infrastructure, and endpoint configuration details."""
    return {
        "environment": "aws-lambda" if os.getenv("AWS_LAMBDA_FUNCTION_NAME") else "container/local-server",
        "aws_region": os.getenv("AWS_REGION", "ap-south-1"),
        "s3_bucket_configured": bool(os.getenv("S3_BUCKET")),
        "dynamodb_table_configured": bool(os.getenv("DYNAMODB_TABLE")),
        "kaggle_dataset": DEFAULT_KAGGLE_DATASET,
        "model_path": MODEL_PATH,
        "scheduler_enabled": scheduler.status()["enabled"],
        "scheduler_running": scheduler.running,
        "api_docs_url": "/docs",
        "endpoints": [
            "/api/v1/health",
            "/api/v1/app/details",
            "/api/v1/flow",
            "/api/v1/deployment",
            "/api/v1/data/status",
            "/api/v1/preprocessing/summary",
            "/api/v1/eda/summary",
            "/api/v1/model/metrics",
            "/api/v1/monitoring",
            "/api/v1/logs",
            "/api/v1/pipeline/run",
            "/api/v1/predict",
        ],
    }


@app.post("/api/v1/data/download-kaggle")
def download_from_kaggle():
    """Force download of the public Kaggle dataset via the official kaggle library."""
    try:
        path = ensure_dataset(force_kaggle=True, allow_synthetic_fallback=False)
        return {"status": "downloaded", "dataset_metadata": get_dataset_metadata(), "path": str(path)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/v1/pipeline/run")
def trigger_pipeline():
    try:
        result = run_pipeline(trigger="api")
        return {"status": "completed", **result}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/api/v1/data/status")
def data_status():
    path = ensure_dataset()
    df = load_dataset(path, coerce_numeric=False)
    df_coerced = load_dataset(path, coerce_numeric=True)
    return {
        "dataset": str(path),
        "dataset_metadata": get_dataset_metadata(),
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_cells": int(df_coerced.isna().sum().sum()),
        "missing_by_column": {k: int(v) for k, v in df_coerced.isna().sum().items() if v > 0},
    }


@app.get("/api/v1/preprocessing/summary")
def preprocessing_summary():
    if PIPELINE_REPORT_PATH.exists():
        data = json.loads(PIPELINE_REPORT_PATH.read_text())
        return {"status": "from_latest_pipeline", **data["quality_report"]}
    raw = load_dataset(coerce_numeric=False)
    _, quality = validate_and_clean(raw)
    return {"status": "computed_on_demand", **quality}


@app.get("/api/v1/eda/summary")
def eda_summary():
    if EDA_REPORT_PATH.exists():
        return json.loads(EDA_REPORT_PATH.read_text())
    df = load_dataset()
    clean, _ = validate_and_clean(df)
    model = joblib.load(MODEL_PATH) if Path(MODEL_PATH).exists() else None
    return run_eda(clean, model_pipeline=model)


@app.get("/api/v1/model/metrics")
def model_metrics():
    if not Path(METRICS_PATH).exists():
        raise HTTPException(status_code=404, detail="Metrics not found. Train the model first.")
    return json.loads(Path(METRICS_PATH).read_text())


@app.post("/api/v1/predict")
def predict(request: PredictionRequest):
    try:
        model = get_model()
        inputs = [c.model_dump() for c in request.customers]
        results = predict_records(model, inputs)
        audit_record = {
            "prediction_id": str(uuid4()),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "customer_count": len(results),
            "predictions_json": json.dumps(results),
        }
        try:
            log_prediction(audit_record)
        except Exception:
            pass
        return {"predictions": results, "count": len(results), "audit_id": audit_record["prediction_id"]}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/api/v1/logs")
def activity_logs(limit: int = Query(50, ge=1, le=500)):
    logs = load_activity_logs(limit=limit)
    return {"count": len(logs), "logs": logs}


@app.get("/api/v1/monitoring")
def monitoring():
    logs = load_activity_logs(limit=20)
    if not PIPELINE_REPORT_PATH.exists():
        return {
            "status": "not_run",
            "message": "Run the pipeline to generate monitoring data.",
            "scheduler": scheduler.status(),
            "recent_activity_logs": logs,
        }
    data = json.loads(PIPELINE_REPORT_PATH.read_text())
    return {
        "status": "available",
        "latest_run_id": data.get("run_id"),
        "latest_trigger": data.get("trigger"),
        "latest_finished_at": data.get("finished_at"),
        "duration_seconds": data.get("duration_seconds"),
        "scheduler": scheduler.status(),
        "quality_report": data["quality_report"],
        "model_metrics": data["metrics"],
        "recent_activity_logs": logs,
        "checked_at": datetime.now(timezone.utc).isoformat(),
    }
