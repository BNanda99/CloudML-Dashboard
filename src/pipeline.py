from datetime import datetime, timezone
import json
from pathlib import Path
import time
from uuid import uuid4
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from src.data import ensure_dataset, get_dataset_metadata, load_dataset
from src.eda import run_eda
from src.logging_store import append_activity_log, get_pipeline_logger
from src.model import train_model

logger = get_pipeline_logger()

CLEAN_DATA_PATH = Path("data/processed/customer_churn_clean.csv")
NORMALIZED_DATA_PATH = Path("data/processed/customer_churn_normalized.csv")
CONTINUOUS_NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def normalize_numeric_features(
    df: pd.DataFrame,
    cols: list[str] | None = None
) -> tuple[pd.DataFrame, dict]:
    """Min-Max normalize continuous numeric columns to [0, 1] and summarize before/after stats."""
    target_cols = [c for c in (cols or CONTINUOUS_NUMERIC_COLS) if c in df.columns]
    normalized = df.copy()
    stats = {}

    if target_cols:
        scaler = MinMaxScaler()
        before = df[target_cols].agg(["min", "max", "mean", "std"]).round(4).to_dict()
        normalized[target_cols] = scaler.fit_transform(df[target_cols]).round(6)
        after = normalized[target_cols].agg(["min", "max", "mean", "std"]).round(4).to_dict()
        stats = {
            "method": "MinMaxScaler (0-1)",
            "columns": target_cols,
            "before": before,
            "after": after,
        }

    return normalized, stats


def validate_and_clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Perform schema checks, missing-value imputation, IQR capping, normalization stats, and summaries."""
    work = df.copy()
    dtypes_before = {col: str(dtype) for col, dtype in work.dtypes.items()}
    if "TotalCharges" in work:
        work["TotalCharges"] = pd.to_numeric(work["TotalCharges"], errors="coerce")

    missing_before = {k: int(v) for k, v in work.isna().sum().items() if v > 0}
    summary_before = json.loads(work.select_dtypes(include="number").describe().round(4).to_json())

    report = {
        "rows_before": int(len(work)),
        "duplicate_rows": int(work.duplicated(subset=["customerID"]).sum()) if "customerID" in work else int(work.duplicated().sum()),
        "dtypes_before": dtypes_before,
        "missing_values_before": missing_before,
        "summary_statistics_before": summary_before,
    }

    work = work.drop_duplicates(subset=["customerID"] if "customerID" in work else None).copy()

    imputed_values = {"numeric": {}, "categorical": {}}
    for col in work.select_dtypes(include="number").columns:
        null_count = int(work[col].isna().sum())
        if null_count > 0:
            fill_val = float(work[col].median())
            work[col] = work[col].fillna(fill_val)
            imputed_values["numeric"][col] = {"strategy": "median", "fill_value": round(fill_val, 4), "imputed_count": null_count}

    for col in work.select_dtypes(include=["object", "category", "bool"]).columns:
        null_count = int(work[col].isna().sum())
        if null_count > 0:
            mode_series = work[col].mode(dropna=True)
            fill_val = str(mode_series.iloc[0]) if not mode_series.empty else "Unknown"
            work[col] = work[col].fillna(fill_val)
            imputed_values["categorical"][col] = {"strategy": "most_frequent", "fill_value": fill_val, "imputed_count": null_count}

    # Cap continuous numeric columns at IQR fences without dropping rows.
    for col in work.select_dtypes(include="number").columns:
        if col == "SeniorCitizen":
            continue
        q1, q3 = work[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        if pd.notna(iqr) and iqr > 0:
            work[col] = work[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

    _, normalization_summary = normalize_numeric_features(work)

    report["imputed_values"] = imputed_values
    report["dtypes_after"] = {col: str(dtype) for col, dtype in work.dtypes.items()}
    report["missing_values_after"] = {k: int(v) for k, v in work.isna().sum().items() if v > 0}
    report["missing_cells_after"] = int(work.isna().sum().sum())
    report["rows_after"] = int(len(work))
    report["columns"] = int(work.shape[1])
    report["summary_statistics_after"] = json.loads(work.select_dtypes(include="number").describe().round(4).to_json())
    report["normalization_summary"] = normalization_summary
    return work, report


def run_pipeline(
    data_path: str = "data/raw/customer_churn.csv",
    model_path: str = "artifacts/churn_pipeline.joblib",
    trigger: str = "manual",
) -> dict:
    """Execute end-to-end DataOps pipeline: ingestion, preprocessing (1.3), training, EDA (1.4), and logging (1.5)."""
    run_id = str(uuid4())[:8]
    started_at = datetime.now(timezone.utc).isoformat()
    pipeline_t0 = time.perf_counter()
    steps = []

    logger.info("Starting pipeline run_id=%s trigger=%s", run_id, trigger)
    try:
        # Step 1.2: Data Ingestion
        t0 = time.perf_counter()
        ensure_dataset(Path(data_path))
        raw = load_dataset(data_path, coerce_numeric=False)
        dataset_meta = get_dataset_metadata()
        steps.append({
            "step": "1.2_data_ingestion",
            "status": "completed",
            "duration_seconds": round(time.perf_counter() - t0, 3),
            "details": f"Loaded {len(raw)} rows from {dataset_meta.get('source', 'csv')}",
        })

        # Step 1.3: Data Pre-processing
        t0 = time.perf_counter()
        clean, quality = validate_and_clean(raw)
        normalized, _ = normalize_numeric_features(clean)
        CLEAN_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        clean.to_csv(CLEAN_DATA_PATH, index=False)
        normalized.to_csv(NORMALIZED_DATA_PATH, index=False)
        steps.append({
            "step": "1.3_preprocessing",
            "status": "completed",
            "duration_seconds": round(time.perf_counter() - t0, 3),
            "details": (
                f"Imputed {sum(v['imputed_count'] for v in quality['imputed_values']['numeric'].values())} numeric nulls, "
                f"normalized {len(quality['normalization_summary'].get('columns', []))} columns"
            ),
        })

        # Model training (used for evaluation + RF feature importance in EDA)
        t0 = time.perf_counter()
        model, metrics = train_model(clean, model_path=model_path)
        steps.append({
            "step": "model_training",
            "status": "completed",
            "duration_seconds": round(time.perf_counter() - t0, 3),
            "details": f"Trained RandomForest (accuracy={metrics['accuracy']:.3f}, roc_auc={metrics['roc_auc']:.3f})",
        })

        # Step 1.4: Exploratory Data Analysis
        t0 = time.perf_counter()
        eda_report = run_eda(clean, model_pipeline=model)
        steps.append({
            "step": "1.4_eda",
            "status": "completed",
            "duration_seconds": round(time.perf_counter() - t0, 3),
            "details": (
                f"Computed correlations, {len(eda_report['binning_summary'])} binned features, "
                f"{eda_report['encoding_summary']['encoded_feature_count']} encoded features, and feature importance"
            ),
        })

        finished_at = datetime.now(timezone.utc).isoformat()
        total_duration = round(time.perf_counter() - pipeline_t0, 3)

        result = {
            "run_id": run_id,
            "trigger": trigger,
            "started_at": started_at,
            "finished_at": finished_at,
            "duration_seconds": total_duration,
            "dataset_metadata": dataset_meta,
            "quality_report": quality,
            "eda_highlights": {
                "categorical_cramers_v_with_churn": eda_report["categorical_cramers_v_with_churn"],
                "binning_summary": eda_report["binning_summary"],
                "encoded_feature_count": eda_report["encoding_summary"]["encoded_feature_count"],
                "top_feature_importances": eda_report["feature_importance"]["random_forest"][:5],
            },
            "metrics": metrics,
            "steps": steps,
        }

        Path("artifacts").mkdir(exist_ok=True)
        Path("artifacts/pipeline_report.json").write_text(json.dumps(result, indent=2))

        log_entry = {
            "run_id": run_id,
            "trigger": trigger,
            "status": "success",
            "started_at": started_at,
            "finished_at": finished_at,
            "duration_seconds": total_duration,
            "rows_processed": quality["rows_after"],
            "missing_cells_before": sum(quality["missing_values_before"].values()),
            "missing_cells_after": quality["missing_cells_after"],
            "encoded_features": eda_report["encoding_summary"]["encoded_feature_count"],
            "roc_auc": round(metrics["roc_auc"], 4),
            "accuracy": round(metrics["accuracy"], 4),
            "steps": steps,
        }
        append_activity_log(log_entry)
        logger.info("Completed pipeline run_id=%s duration=%.3fs roc_auc=%.4f", run_id, total_duration, metrics["roc_auc"])

        from src.aws_storage import upload_artifact
        upload_artifact(data_path, "raw/customer_churn.csv")
        upload_artifact(str(CLEAN_DATA_PATH), "processed/customer_churn_clean.csv")
        upload_artifact(str(NORMALIZED_DATA_PATH), "processed/customer_churn_normalized.csv")
        upload_artifact(model_path, "models/churn_pipeline.joblib")
        upload_artifact(str(Path(model_path).with_suffix(".metrics.json")), "reports/model_metrics.json")
        upload_artifact("artifacts/eda_report.json", "reports/eda_report.json")
        upload_artifact("artifacts/pipeline_report.json", "reports/pipeline_report.json")
        upload_artifact("artifacts/activity_logs.jsonl", "logs/activity_logs.jsonl")
        return result
    except Exception as exc:
        finished_at = datetime.now(timezone.utc).isoformat()
        append_activity_log({
            "run_id": run_id,
            "trigger": trigger,
            "status": "failed",
            "started_at": started_at,
            "finished_at": finished_at,
            "duration_seconds": round(time.perf_counter() - pipeline_t0, 3),
            "error": str(exc),
            "steps": steps,
        })
        logger.exception("Pipeline run_id=%s failed: %s", run_id, exc)
        raise


if __name__ == "__main__":
    print(json.dumps(run_pipeline(), indent=2))
