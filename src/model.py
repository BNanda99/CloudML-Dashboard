from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix

TARGET = "Churn"
DROP_COLUMNS = ["customerID"]


def build_pipeline(X: pd.DataFrame) -> Pipeline:
    categorical = X.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    prep = ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical)
    ])
    return Pipeline([
        ("preprocessor", prep),
        ("classifier", RandomForestClassifier(
            n_estimators=250, max_depth=12, min_samples_leaf=3,
            class_weight="balanced", random_state=42, n_jobs=-1
        ))
    ])


def _extract_top_importances(pipeline: Pipeline, top_n: int = 12) -> list[dict]:
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pipeline.named_steps["classifier"].feature_importances_
    pairs = sorted(zip(names, importances), key=lambda item: item[1], reverse=True)
    return [
        {
            "feature": str(name).replace("numeric__", "").replace("categorical__", ""),
            "importance": round(float(val), 4),
        }
        for name, val in pairs[:top_n]
    ]


def train_model(df: pd.DataFrame, model_path: str = "artifacts/churn_pipeline.joblib"):
    if TARGET not in df.columns:
        raise ValueError(f"Dataset must contain target column '{TARGET}'.")
    clean = df.dropna(subset=[TARGET]).copy()
    y = clean[TARGET].map({"Yes": 1, "No": 0}).astype(int) if clean[TARGET].dtype == object else clean[TARGET].astype(int)
    X = clean.drop(columns=[TARGET] + [c for c in DROP_COLUMNS if c in clean.columns])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline = build_pipeline(X_train)
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)
    probs = pipeline.predict_proba(X_test)[:, 1]
    metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "precision": float(precision_score(y_test, preds, zero_division=0)),
        "recall": float(recall_score(y_test, preds, zero_division=0)),
        "f1": float(f1_score(y_test, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probs)),
        "test_rows": int(len(y_test)),
        "train_rows": int(len(y_train)),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
        "top_feature_importances": _extract_top_importances(pipeline),
        "target": TARGET,
        "model": "RandomForestClassifier",
        "version": "1.0.0"
    }
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    path.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2))
    try:
        import mlflow
        import os
        tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment("CloudML-Customer-Churn")
        with mlflow.start_run(run_name="random-forest-churn"):
            mlflow.log_params({
                "algorithm": "RandomForestClassifier",
                "n_estimators": 250,
                "max_depth": 12,
                "test_size": 0.2,
                "random_state": 42
            })
            mlflow.log_metrics({k: v for k, v in metrics.items()
                                if isinstance(v, (int, float)) and not isinstance(v, bool)})
            mlflow.log_dict(metrics, "evaluation_metrics.json")
    except ImportError:
        pass
    return pipeline, metrics


def predict_records(model, records: list[dict]) -> list[dict]:
    frame = pd.DataFrame(records)
    if "customerID" in frame:
        frame = frame.drop(columns=["customerID"])
    probabilities = model.predict_proba(frame)[:, 1]
    labels = model.predict(frame)
    return [
        {"churn_prediction": "Yes" if int(label) == 1 else "No",
         "churn_probability": round(float(prob), 4)}
        for label, prob in zip(labels, probabilities)
    ]
