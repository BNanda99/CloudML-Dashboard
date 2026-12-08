import argparse
from pathlib import Path
import sys
import time

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from src.pipeline import run_pipeline

try:
    from prefect import flow, task
    PREFECT_AVAILABLE = True
except ImportError:
    PREFECT_AVAILABLE = False

    def task(*_args, **_kwargs):
        def decorator(fn):
            return fn
        return decorator

    def flow(*_args, **_kwargs):
        def decorator(fn):
            return fn
        return decorator


@task(retries=2, retry_delay_seconds=10, log_prints=True)
def execute_ml_pipeline(trigger: str = "prefect"):
    """Execute ingestion, preprocessing (1.3), training, EDA (1.4), and activity logging (1.5)."""
    return run_pipeline(trigger=trigger)


@flow(name="cloudml-customer-churn-pipeline", log_prints=True)
def customer_churn_flow(trigger: str = "prefect"):
    """Orchestrates Kaggle ingestion, preprocessing, EDA, model training, and logging."""
    result = execute_ml_pipeline(trigger=trigger)
    print(
        f"Pipeline completed (run_id={result['run_id']}). "
        f"ROC-AUC: {result['metrics']['roc_auc']:.4f}"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run or serve the CloudML DataOps pipeline.")
    parser.add_argument("--serve", action="store_true", help="Run continuously every 2 minutes.")
    parser.add_argument("--interval", type=int, default=120, help="Schedule interval in seconds (default: 120).")
    args = parser.parse_args()

    if args.serve:
        if PREFECT_AVAILABLE:
            customer_churn_flow.serve(
                name="cloudml-every-2-min",
                interval=args.interval,
                parameters={"trigger": "prefect_2min"},
            )
        else:
            print(f"Prefect not installed; running built-in scheduler every {args.interval}s (Ctrl+C to stop).")
            while True:
                customer_churn_flow(trigger="scheduled_2min")
                time.sleep(args.interval)
    else:
        customer_churn_flow()
