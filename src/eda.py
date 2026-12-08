import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.feature_selection import mutual_info_classif

EDA_REPORT_PATH = Path("artifacts/eda_report.json")


def compute_cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Calculate Cramér's V association statistic between two categorical series."""
    confusion = pd.crosstab(x.fillna("Missing"), y.fillna("Missing"))
    if confusion.shape[0] < 2 or confusion.shape[1] < 2:
        return 0.0
    chi2 = chi2_contingency(confusion)[0]
    n = confusion.sum().sum()
    if n == 0:
        return 0.0
    min_dim = min(confusion.shape) - 1
    if min_dim <= 0:
        return 0.0
    return round(float(np.sqrt(chi2 / (n * min_dim))), 4)


def build_binned_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Discretize continuous numeric columns into interpretable bands and summarize churn."""
    binned = df.copy()
    summary = {}

    if "tenure" in binned.columns:
        binned["tenure_group"] = pd.cut(
            binned["tenure"],
            bins=[-1, 12, 24, 48, 100],
            labels=["0-12m", "13-24m", "25-48m", "49+m"],
        )
        summary["tenure_group"] = _summarize_bin(binned, "tenure_group")

    if "MonthlyCharges" in binned.columns:
        binned["monthly_charges_band"] = pd.cut(
            binned["MonthlyCharges"],
            bins=[-1, 35, 70, float("inf")],
            labels=["Low (<35)", "Medium (35-70)", "High (>70)"],
        )
        summary["monthly_charges_band"] = _summarize_bin(binned, "monthly_charges_band")

    return binned, summary


def _summarize_bin(df: pd.DataFrame, bin_col: str) -> list[dict]:
    if "Churn" not in df.columns:
        counts = df[bin_col].value_counts().sort_index()
        return [{"bin": str(k), "count": int(v)} for k, v in counts.items()]

    grouped = (
        df.assign(_churn_bin=(df["Churn"] == "Yes").astype(int))
        .groupby(bin_col, observed=False)["_churn_bin"]
        .agg(["count", "mean"])
        .reset_index()
    )
    return [
        {
            "bin": str(row[bin_col]),
            "count": int(row["count"]),
            "churn_rate": round(float(row["mean"]), 4),
        }
        for _, row in grouped.iterrows()
    ]


def encode_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Encode target and categorical features into numeric form for correlation and ML analysis."""
    work = df.copy()
    if "customerID" in work.columns:
        work = work.drop(columns=["customerID"])

    if "Churn" in work.columns and work["Churn"].dtype == object:
        work["Churn"] = work["Churn"].map({"Yes": 1, "No": 0}).astype(int)

    categorical_cols = work.select_dtypes(include=["object", "category", "bool"]).columns.tolist()
    encoded = pd.get_dummies(work, columns=categorical_cols, drop_first=False, dtype=int)

    churn_corr = {}
    if "Churn" in encoded.columns:
        corr_series = encoded.corr(numeric_only=True)["Churn"].drop(labels=["Churn"]).dropna()
        top_corr = corr_series.reindex(corr_series.abs().sort_values(ascending=False).index).head(15)
        churn_corr = {col: round(float(val), 4) for col, val in top_corr.items()}

    summary = {
        "original_columns": int(df.shape[1]),
        "categorical_columns_encoded": categorical_cols,
        "encoded_feature_count": int(encoded.shape[1]),
        "encoded_columns_sample": encoded.columns.tolist()[:25],
        "top_encoded_correlations_with_churn": churn_corr,
    }
    return encoded, summary


def compute_feature_importance(encoded_df: pd.DataFrame, model_pipeline=None) -> dict:
    """Compute mutual information feature scores and extract Random Forest feature importances."""
    result: dict = {"mutual_information": [], "random_forest": []}
    if "Churn" in encoded_df.columns:
        X = encoded_df.drop(columns=["Churn"]).fillna(0)
        y = encoded_df["Churn"]
        mi_scores = mutual_info_classif(X, y, random_state=42)
        mi_pairs = sorted(zip(X.columns, mi_scores), key=lambda item: item[1], reverse=True)
        result["mutual_information"] = [
            {"feature": col, "score": round(float(score), 4)}
            for col, score in mi_pairs[:15]
        ]

    if model_pipeline is not None:
        try:
            prep = model_pipeline.named_steps["preprocessor"]
            clf = model_pipeline.named_steps["classifier"]
            names = prep.get_feature_names_out()
            importances = clf.feature_importances_
            rf_pairs = sorted(zip(names, importances), key=lambda item: item[1], reverse=True)
            result["random_forest"] = [
                {"feature": str(name).replace("numeric__", "").replace("categorical__", ""), "importance": round(float(imp), 4)}
                for name, imp in rf_pairs[:15]
            ]
        except Exception:
            pass

    return result


def run_eda(
    df: pd.DataFrame,
    model_pipeline=None,
    output_path: str | Path = EDA_REPORT_PATH,
) -> dict:
    """Run full EDA: correlations (numeric & categorical), binning, encoding, feature importance, distributions."""
    work = df.copy()
    if "Churn" in work.columns:
        work["Churn_binary"] = (work["Churn"] == "Yes").astype(int)

    numeric_cols = work.select_dtypes(include="number").columns.tolist()
    pearson_corr = work[numeric_cols].corr(method="pearson").round(4).to_dict()
    spearman_corr = work[numeric_cols].corr(method="spearman").round(4).to_dict()

    categorical_cols = [
        c for c in work.select_dtypes(include=["object", "category", "bool"]).columns
        if c not in ("customerID", "Churn")
    ]
    cramers_vs_churn = {}
    if "Churn" in work.columns:
        cramers_vs_churn = {
            col: compute_cramers_v(work[col], work["Churn"])
            for col in categorical_cols
        }
        cramers_vs_churn = dict(sorted(cramers_vs_churn.items(), key=lambda x: x[1], reverse=True))

    key_cats = [c for c in ["Contract", "InternetService", "PaymentMethod", "TechSupport", "OnlineSecurity"] if c in work.columns]
    categorical_matrix = {
        c1: {c2: compute_cramers_v(work[c1], work[c2]) for c2 in key_cats}
        for c1 in key_cats
    }

    _, binning_summary = build_binned_features(df)
    encoded_df, encoding_summary = encode_features(df)
    feature_importance = compute_feature_importance(encoded_df, model_pipeline=model_pipeline)

    bivariate_churn = {}
    if "Churn" in df.columns:
        for col in ["Contract", "InternetService", "PaymentMethod", "PaperlessBilling"]:
            if col in df.columns:
                rates = (
                    df.assign(_churn=(df["Churn"] == "Yes").astype(int))
                    .groupby(col)["_churn"]
                    .agg(["count", "mean"])
                )
                bivariate_churn[col] = {
                    str(idx): {"count": int(r["count"]), "churn_rate": round(float(r["mean"]), 4)}
                    for idx, r in rates.iterrows()
                }

    report = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "churn_distribution": df["Churn"].value_counts(dropna=False).to_dict() if "Churn" in df.columns else {},
        "numeric_summary": json.loads(df.select_dtypes(include="number").describe().round(4).to_json()),
        "numeric_pearson_correlation": pearson_corr,
        "numeric_spearman_correlation": spearman_corr,
        "categorical_cramers_v_with_churn": cramers_vs_churn,
        "categorical_cramers_v_matrix": categorical_matrix,
        "binning_summary": binning_summary,
        "encoding_summary": encoding_summary,
        "feature_importance": feature_importance,
        "bivariate_churn_rates": bivariate_churn,
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    return report
