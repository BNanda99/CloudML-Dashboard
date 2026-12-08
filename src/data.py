from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import shutil
import contextlib
import numpy as np
import pandas as pd

RAW_PATH = Path(os.getenv("DATA_PATH", "data/raw/customer_churn.csv"))
DATASET_META_PATH = Path("artifacts/dataset_metadata.json")
DEFAULT_KAGGLE_DATASET = os.getenv("KAGGLE_DATASET", "blastchar/telco-customer-churn")


def _has_kaggle_credentials() -> bool:
    if os.getenv("KAGGLE_API_TOKEN"):
        return True
    if os.getenv("KAGGLE_USERNAME") and os.getenv("KAGGLE_KEY"):
        return True
    config_dir = Path(os.getenv("KAGGLE_CONFIG_DIR", str(Path.home() / ".kaggle")))
    return (config_dir / "kaggle.json").exists() or (config_dir / "access_token").exists()


def _prepare_kaggle_config_dir() -> None:
    if os.getenv("KAGGLE_CONFIG_DIR"):
        return
    default_dir = Path.home() / ".kaggle"
    if default_dir.exists():
        return
    try:
        default_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        fallback_dir = Path("/tmp/.kaggle")
        fallback_dir.mkdir(parents=True, exist_ok=True)
        os.environ["KAGGLE_CONFIG_DIR"] = str(fallback_dir)


def generate_sample_data(n: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Create a reproducible, Telco-style churn dataset as an offline fallback."""
    rng = np.random.default_rng(seed)
    gender = rng.choice(["Female", "Male"], n)
    senior = rng.binomial(1, 0.16, n)
    partner = rng.choice(["Yes", "No"], n, p=[0.48, 0.52])
    dependents = np.where(partner == "Yes",
                          rng.choice(["Yes", "No"], n, p=[0.42, 0.58]),
                          rng.choice(["Yes", "No"], n, p=[0.10, 0.90]))
    tenure = rng.integers(0, 73, n)
    phone = rng.choice(["Yes", "No"], n, p=[0.9, 0.1])
    internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.34, 0.49, 0.17])
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.23, 0.22])
    paperless = rng.choice(["Yes", "No"], n, p=[0.6, 0.4])
    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        n, p=[0.34, 0.18, 0.24, 0.24])

    def service(present):
        return np.where(present, rng.choice(["Yes", "No"], n, p=[0.58, 0.42]), "No internet service")

    online_security = service(internet != "No")
    online_backup = service(internet != "No")
    device_protection = service(internet != "No")
    tech_support = service(internet != "No")
    streaming_tv = service(internet != "No")
    streaming_movies = service(internet != "No")
    multiple_lines = np.where(phone == "Yes", rng.choice(["Yes", "No"], n), "No phone service")
    monthly = 20 + (internet == "Fiber optic") * 28 + (phone == "Yes") * 15
    monthly = monthly + rng.normal(0, 9, n)
    monthly = np.clip(monthly, 18, 125).round(2)
    total = (monthly * tenure + rng.normal(0, 35, n)).clip(0).round(2)

    logit = (
        -1.25
        + 1.05 * (contract == "Month-to-month")
        - 0.85 * (contract == "Two year")
        - 0.035 * tenure
        + 0.75 * (internet == "Fiber optic")
        + 0.55 * (payment == "Electronic check")
        + 0.38 * (tech_support == "No")
        + 0.25 * (paperless == "Yes")
        + 0.35 * senior
        - 0.25 * (partner == "Yes")
    )
    prob = 1 / (1 + np.exp(-logit))
    churn = np.where(rng.random(n) < prob, "Yes", "No")

    df = pd.DataFrame({
        "customerID": [f"C{idx:06d}" for idx in range(n)],
        "gender": gender, "SeniorCitizen": senior, "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
        "MultipleLines": multiple_lines, "InternetService": internet,
        "OnlineSecurity": online_security, "OnlineBackup": online_backup,
        "DeviceProtection": device_protection, "TechSupport": tech_support,
        "StreamingTV": streaming_tv, "StreamingMovies": streaming_movies,
        "Contract": contract, "PaperlessBilling": paperless,
        "PaymentMethod": payment, "MonthlyCharges": monthly,
        "TotalCharges": total, "Churn": churn
    })
    for col in ["TotalCharges", "OnlineSecurity", "TechSupport"]:
        mask = rng.random(n) < 0.012
        df.loc[mask, col] = np.nan
    return df


def _write_dataset_metadata(source: str, dataset_ref: str, path: Path, original_filename: str) -> dict:
    df = pd.read_csv(path)
    meta = {
        "source": source,
        "dataset": dataset_ref,
        "path": str(path),
        "original_filename": original_filename,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "downloaded_at": datetime.now(timezone.utc).isoformat()
    }
    DATASET_META_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATASET_META_PATH.write_text(json.dumps(meta, indent=2))
    return meta


def get_dataset_metadata() -> dict:
    if DATASET_META_PATH.exists():
        return json.loads(DATASET_META_PATH.read_text())
    return {
        "source": "unknown",
        "dataset": DEFAULT_KAGGLE_DATASET,
        "path": str(RAW_PATH)
    }


def download_kaggle_dataset(
    dataset: str = DEFAULT_KAGGLE_DATASET,
    target_path: Path = RAW_PATH,
    force: bool = False
) -> Path:
    """Download a public dataset from Kaggle using the official kaggle library."""
    target = Path(target_path)
    if target.exists() and not force:
        return target

    _prepare_kaggle_config_dir()
    # Suppress kaggle's import-time auth help banner when running anonymously.
    with contextlib.redirect_stdout(io.StringIO()):
        from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    if _has_kaggle_credentials():
        api.authenticate()

    download_dir = target.parent / "_kaggle_tmp"
    if download_dir.exists():
        shutil.rmtree(download_dir)
    download_dir.mkdir(parents=True, exist_ok=True)

    try:
        api.dataset_download_files(dataset, path=str(download_dir), force=True, quiet=True, unzip=True)
        csv_files = sorted(download_dir.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV file found in Kaggle dataset '{dataset}'.")
        source_csv = csv_files[0]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(source_csv), str(target))
        _write_dataset_metadata("kaggle", dataset, target, source_csv.name)
        return target
    finally:
        if download_dir.exists():
            shutil.rmtree(download_dir, ignore_errors=True)


def ensure_dataset(
    path: Path = RAW_PATH,
    n: int = 5000,
    force_kaggle: bool = False,
    allow_synthetic_fallback: bool = True
) -> Path:
    target = Path(path)
    if target.exists() and not force_kaggle:
        if not DATASET_META_PATH.exists():
            _write_dataset_metadata("local_csv", DEFAULT_KAGGLE_DATASET, target, target.name)
        return target

    try:
        return download_kaggle_dataset(DEFAULT_KAGGLE_DATASET, target_path=target, force=force_kaggle)
    except Exception as exc:
        if not allow_synthetic_fallback:
            raise RuntimeError(f"Failed to download Kaggle dataset '{DEFAULT_KAGGLE_DATASET}': {exc}") from exc
        target.parent.mkdir(parents=True, exist_ok=True)
        generate_sample_data(n=n).to_csv(target, index=False)
        _write_dataset_metadata("synthetic_fallback", f"synthetic ({exc})", target, target.name)
        return target


def load_dataset(path: str | Path = RAW_PATH, coerce_numeric: bool = True) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        ensure_dataset(p)
    df = pd.read_csv(p)
    if coerce_numeric and "TotalCharges" in df:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df
