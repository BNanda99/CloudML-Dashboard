import contextlib
from datetime import datetime, timezone
import io
import json
import os
from pathlib import Path
import shutil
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


def _write_dataset_metadata(source: str, dataset_ref: str, path: Path, original_filename: str) -> dict:
    df = pd.read_csv(path)
    meta = {
        "source": source,
        "dataset": dataset_ref,
        "path": str(path),
        "original_filename": original_filename,
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
    }
    DATASET_META_PATH.parent.mkdir(parents=True, exist_ok=True)
    DATASET_META_PATH.write_text(json.dumps(meta, indent=2))
    return meta


def get_dataset_metadata() -> dict:
    if DATASET_META_PATH.exists():
        return json.loads(DATASET_META_PATH.read_text())
    return {
        "source": "kaggle",
        "dataset": DEFAULT_KAGGLE_DATASET,
        "path": str(RAW_PATH),
    }


def download_kaggle_dataset(
    dataset: str = DEFAULT_KAGGLE_DATASET,
    target_path: Path = RAW_PATH,
    force: bool = False,
) -> Path:
    """Download the public dataset from Kaggle using the official kaggle library."""
    target = Path(target_path)
    if target.exists() and not force:
        return target

    _prepare_kaggle_config_dir()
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


def ensure_dataset(path: Path = RAW_PATH, force_kaggle: bool = False) -> Path:
    target = Path(path)
    if target.exists() and not force_kaggle:
        if not DATASET_META_PATH.exists():
            _write_dataset_metadata("kaggle", DEFAULT_KAGGLE_DATASET, target, target.name)
        return target
    return download_kaggle_dataset(DEFAULT_KAGGLE_DATASET, target_path=target, force=force_kaggle)


def load_dataset(path: str | Path = RAW_PATH, coerce_numeric: bool = True) -> pd.DataFrame:
    p = Path(path)
    if not p.exists():
        ensure_dataset(p)
    df = pd.read_csv(p)
    if coerce_numeric and "TotalCharges" in df:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df
