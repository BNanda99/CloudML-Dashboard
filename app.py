import json
from pathlib import Path
from time import perf_counter
import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import requests
import seaborn as sns
import streamlit as st
from src.data import ensure_dataset, get_dataset_metadata, load_dataset
from src.eda import EDA_REPORT_PATH, build_binned_features, run_eda
from src.logging_store import LOG_FILE, load_activity_logs
from src.model import predict_records, train_model
from src.pipeline import (
    CLEAN_DATA_PATH,
    NORMALIZED_DATA_PATH,
    normalize_numeric_features,
    run_pipeline,
    validate_and_clean,
)

st.set_page_config(page_title="CloudML | Customer Churn DataOps & API Platform", page_icon="☁️", layout="wide")
st.title("☁️ CloudML — Customer Churn DataOps & API Platform")
st.caption("Kaggle Data Ingestion · Preprocessing · Exploratory Data Analysis · 2-Min DataOps · REST API")

ensure_dataset()
df_raw = load_dataset(coerce_numeric=False)
df_coerced = load_dataset(coerce_numeric=True)
dataset_meta = get_dataset_metadata()

with st.sidebar:
    st.header("Navigation")
    page = st.radio(
        "Choose module",
        [
            "Overview",
            "Data Ingestion & Preprocessing",
            "Exploratory Data Analysis",
            "Model Training & Prediction",
            "DataOps & Cloud Dashboard",
            "API Access & Testing",
        ],
    )
    st.divider()
    st.caption(f"Source: {dataset_meta.get('source', 'kaggle')} ({dataset_meta.get('dataset', '')})")
    st.caption(f"Records: {len(df_raw):,} | Columns: {df_raw.shape[1]}")
    st.caption("Orchestration: Prefect Cloud (2-min schedule)")


if page == "Overview":
    st.subheader("Platform Overview")
    logs = load_activity_logs(limit=100)
    a, b, c, d, e = st.columns(5)
    a.metric("Customer records", f"{len(df_raw):,}")
    b.metric("Features", df_raw.shape[1] - 1)
    c.metric("Churn rate", f"{(df_raw['Churn'] == 'Yes').mean():.1%}")
    d.metric("Raw missing cells", f"{int(df_coerced.isna().sum().sum()):,}")
    e.metric("Logged DataOps runs", f"{len(logs):,}")

    st.markdown("### Dataset Source Metadata")
    st.json(dataset_meta)

    st.markdown("### End-to-End Architecture")
    st.write(
        "Kaggle Public Dataset (`blastchar/telco-customer-churn`) → "
        "Preprocessing (1.3) → Exploratory Data Analysis (1.4) → "
        "Random Forest Model → 2-Minute DataOps Automation & Logs (1.5) → FastAPI REST Endpoints (3.1–3.3)"
    )

    col_left, col_right = st.columns(2)
    with col_left:
        counts = df_raw["Churn"].value_counts()
        fig, ax = plt.subplots(figsize=(5, 3.5))
        ax.bar(counts.index.astype(str), counts.values, color=["#2b6cb0", "#e53e3e"])
        ax.set_title("Customer Churn Distribution")
        ax.set_ylabel("Customers")
        st.pyplot(fig)
        plt.close(fig)
    with col_right:
        st.markdown("**Dataset Preview (Raw)**")
        st.dataframe(df_raw.head(12), use_container_width=True)


elif page == "Data Ingestion & Preprocessing":
    st.subheader("1.2 Data Ingestion & 1.3 Data Pre-processing")

    c1, c2 = st.columns(2)
    with c1:
        if st.button("Download / Refresh Kaggle Dataset", type="secondary"):
            with st.spinner("Downloading blastchar/telco-customer-churn via kaggle library..."):
                try:
                    ensure_dataset(force_kaggle=True)
                    st.success("Downloaded latest dataset from Kaggle.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Kaggle download failed: {exc}")
    with c2:
        if st.button("Run Complete DataOps Pipeline (1.3 + 1.4 + Model)", type="primary"):
            with st.spinner("Running ingestion, preprocessing, training, EDA, and logging..."):
                result = run_pipeline(trigger="streamlit")
            st.success(f"Pipeline completed (run_id={result['run_id']}) in {result['duration_seconds']}s.")

    uploaded = st.file_uploader("Or upload a custom CSV dataset (must include a Churn column)", type=["csv"])
    if uploaded:
        candidate = pd.read_csv(uploaded)
        st.dataframe(candidate.head(), use_container_width=True)
        if "Churn" in candidate.columns and st.button("Use uploaded dataset and run pipeline"):
            Path("data/raw").mkdir(parents=True, exist_ok=True)
            candidate.to_csv("data/raw/customer_churn.csv", index=False)
            result = run_pipeline(trigger="streamlit_upload")
            st.success(f"Uploaded dataset processed (run_id={result['run_id']}).")

    clean_df, quality = validate_and_clean(df_raw)
    normalized_df, norm_stats = normalize_numeric_features(clean_df)

    st.markdown("### Column Data Types (Before vs After Coercion & Cleaning)")
    dtypes_df = pd.DataFrame({
        "Column": list(quality["dtypes_before"].keys()),
        "Before Preprocessing": list(quality["dtypes_before"].values()),
        "After Preprocessing": [quality["dtypes_after"][c] for c in quality["dtypes_before"]],
    })
    st.dataframe(dtypes_df, use_container_width=True, hide_index=True)

    st.markdown("### Missing Values Check & Numeric Imputation")
    m1, m2 = st.columns(2)
    with m1:
        st.write("**Missing values before preprocessing**")
        st.json(quality["missing_values_before"] or {"none": 0})
    with m2:
        st.write("**Imputation applied & missing values after**")
        st.json({
            "imputed_values": quality["imputed_values"],
            "missing_values_after": quality["missing_values_after"],
            "missing_cells_after": quality["missing_cells_after"],
        })

    st.markdown("### Summary Statistics (Cleaned Numeric Features)")
    st.dataframe(clean_df.select_dtypes(include="number").describe().T.round(4), use_container_width=True)

    st.markdown("### Normalization (`MinMaxScaler` to [0, 1])")
    if norm_stats:
        n1, n2 = st.columns(2)
        with n1:
            st.write("**Before Normalization**")
            st.dataframe(pd.DataFrame(norm_stats["before"]), use_container_width=True)
        with n2:
            st.write("**After Normalization [0, 1]**")
            st.dataframe(pd.DataFrame(norm_stats["after"]), use_container_width=True)

    st.markdown("**Normalized Dataset Preview**")
    st.dataframe(normalized_df[["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]].head(10), use_container_width=True)

    d1, d2 = st.columns(2)
    if CLEAN_DATA_PATH.exists():
        d1.download_button("Download cleaned CSV", CLEAN_DATA_PATH.read_bytes(), file_name="customer_churn_clean.csv", mime="text/csv")
    if NORMALIZED_DATA_PATH.exists():
        d2.download_button("Download normalized CSV", NORMALIZED_DATA_PATH.read_bytes(), file_name="customer_churn_normalized.csv", mime="text/csv")


elif page == "Exploratory Data Analysis":
    st.subheader("1.4 Exploratory Data Analysis (EDA)")
    clean_df, _ = validate_and_clean(df_raw)
    model_pipe = joblib.load("artifacts/churn_pipeline.joblib") if Path("artifacts/churn_pipeline.joblib").exists() else None

    if EDA_REPORT_PATH.exists():
        eda_report = json.loads(EDA_REPORT_PATH.read_text())
    else:
        eda_report = run_eda(clean_df, model_pipeline=model_pipe)

    st.markdown("### 1. Univariate Analysis (Numeric & Categorical Distributions)")
    u1, u2, u3 = st.columns(3)
    for col_widget, col_name in zip([u1, u2, u3], ["tenure", "MonthlyCharges", "TotalCharges"]):
        with col_widget:
            fig, ax = plt.subplots(figsize=(4.2, 3))
            sns.histplot(clean_df[col_name], kde=True, ax=ax, color="#2b6cb0")
            ax.set_title(f"{col_name} Distribution")
            st.pyplot(fig)
            plt.close(fig)

    st.markdown("### 2. Bivariate Analysis & Correlation Heatmaps")
    b1, b2 = st.columns(2)
    with b1:
        st.markdown("**Numeric Pearson Correlation Heatmap**")
        corr_df = pd.DataFrame(eda_report["numeric_pearson_correlation"])
        fig, ax = plt.subplots(figsize=(5.5, 4))
        sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
        st.pyplot(fig)
        plt.close(fig)
    with b2:
        st.markdown("**Categorical Association with Churn (Cramér's V)**")
        cv = pd.Series(eda_report["categorical_cramers_v_with_churn"]).head(10)
        fig, ax = plt.subplots(figsize=(5.5, 4))
        cv.sort_values().plot(kind="barh", ax=ax, color="#3182ce")
        ax.set_xlabel("Cramér's V")
        ax.set_title("Top Categorical Drivers of Churn")
        st.pyplot(fig)
        plt.close(fig)

    b3, b4 = st.columns(2)
    with b3:
        st.markdown("**Monthly Charges vs Churn (Boxplot)**")
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        sns.boxplot(data=clean_df, x="Churn", y="MonthlyCharges", ax=ax)
        st.pyplot(fig)
        plt.close(fig)
    with b4:
        st.markdown("**Tenure vs Monthly Charges by Churn (Sampled Scatter)**")
        sample_df = clean_df.sample(min(1000, len(clean_df)), random_state=42)
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        sns.scatterplot(data=sample_df, x="tenure", y="MonthlyCharges", hue="Churn", alpha=0.6, ax=ax)
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("### 3. Binning & Binned Churn Rates")
    _, bin_summary = build_binned_features(clean_df)
    bin1, bin2 = st.columns(2)
    with bin1:
        st.write("**Tenure Groups**")
        t_df = pd.DataFrame(bin_summary["tenure_group"])
        st.dataframe(t_df, use_container_width=True, hide_index=True)
        st.bar_chart(t_df.set_index("bin")["churn_rate"])
    with bin2:
        st.write("**Monthly Charges Bands**")
        m_df = pd.DataFrame(bin_summary["monthly_charges_band"])
        st.dataframe(m_df, use_container_width=True, hide_index=True)
        st.bar_chart(m_df.set_index("bin")["churn_rate"])

    st.markdown("### 4. Categorical Encoding Summary & Encoded Correlations")
    enc = eda_report["encoding_summary"]
    st.write(
        f"Original columns: **{enc['original_columns']}** → Encoded numeric features: **{enc['encoded_feature_count']}** "
        f"(categorical columns encoded: {len(enc['categorical_columns_encoded'])})"
    )
    enc_corr_df = pd.DataFrame(
        list(enc["top_encoded_correlations_with_churn"].items()),
        columns=["Encoded Feature", "Correlation with Churn"],
    )
    st.dataframe(enc_corr_df, use_container_width=True, hide_index=True)

    st.markdown("### 5. Feature Importance (Random Forest & Mutual Information)")
    fi1, fi2 = st.columns(2)
    with fi1:
        rf_fi = eda_report["feature_importance"].get("random_forest", [])
        if rf_fi:
            rf_df = pd.DataFrame(rf_fi).set_index("feature")["importance"].sort_values()
            fig, ax = plt.subplots(figsize=(5.5, 4.5))
            rf_df.plot(kind="barh", ax=ax, color="#2f855a")
            ax.set_title("Random Forest Feature Importance")
            st.pyplot(fig)
            plt.close(fig)
        else:
            st.info("Run the pipeline or train the model to compute Random Forest feature importances.")
    with fi2:
        mi_fi = eda_report["feature_importance"].get("mutual_information", [])
        if mi_fi:
            st.write("**Mutual Information Scores**")
            st.dataframe(pd.DataFrame(mi_fi), use_container_width=True, hide_index=True)


elif page == "Model Training & Prediction":
    st.subheader("Model Training & Churn Prediction")
    st.write("Algorithm: Random Forest · Stratified 80/20 split · Median imputation + One-hot encoding + Standard scaling")
    if st.button("Train model", type="primary"):
        with st.spinner("Training model & updating EDA..."):
            clean, quality = validate_and_clean(df_raw)
            model, metrics = train_model(clean)
            run_eda(clean, model_pipeline=model)
            st.success("Model trained and EDA updated.")
            st.json(metrics)

    metrics_path = Path("artifacts/churn_pipeline.metrics.json")
    if metrics_path.exists():
        st.markdown("**Latest Model Metrics**")
        st.json(json.loads(metrics_path.read_text()))

    st.divider()
    st.subheader("Interactive Churn Prediction")
    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            tenure = st.number_input("Tenure (months)", 0, 72, 12)
            monthly = st.number_input("Monthly charges", 0.0, 200.0, 75.0)
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            internet = st.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
        with c2:
            partner = st.selectbox("Has partner?", ["Yes", "No"])
            senior = st.selectbox("Senior citizen?", [0, 1])
            payment = st.selectbox(
                "Payment method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            )
            support = st.selectbox("Tech support?", ["Yes", "No", "No internet service"])
        with c3:
            paperless = st.selectbox("Paperless billing?", ["Yes", "No"])
            security = st.selectbox("Online security?", ["Yes", "No", "No internet service"])
            backup = st.selectbox("Online backup?", ["Yes", "No", "No internet service"])
            phone = st.selectbox("Phone service?", ["Yes", "No"])
        submitted = st.form_submit_button("Predict churn", type="primary")
    if submitted:
        model_path = Path("artifacts/churn_pipeline.joblib")
        if not model_path.exists():
            st.warning("Train the model first.")
        else:
            record = {
                "gender": "Female", "SeniorCitizen": senior, "Partner": partner, "Dependents": "No",
                "tenure": tenure, "PhoneService": phone,
                "MultipleLines": "No" if phone == "Yes" else "No phone service",
                "InternetService": internet, "OnlineSecurity": security, "OnlineBackup": backup,
                "DeviceProtection": "No" if internet != "No" else "No internet service",
                "TechSupport": support, "StreamingTV": "No" if internet != "No" else "No internet service",
                "StreamingMovies": "No" if internet != "No" else "No internet service",
                "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
                "MonthlyCharges": monthly, "TotalCharges": monthly * tenure,
            }
            result = predict_records(joblib.load(model_path), [record])[0]
            st.metric("Churn probability", f"{result['churn_probability']:.1%}")
            if result["churn_prediction"] == "Yes":
                st.error("High churn risk — consider a retention intervention.")
            else:
                st.success("Low churn risk based on this model.")


elif page == "DataOps & Cloud Dashboard":
    st.subheader("1.5 DataOps Automation, 2-Minute Schedule & Activity Logs")
    col_btn, col_info = st.columns([1, 3])
    with col_btn:
        if st.button("Trigger Scheduled Pipeline Run Now", type="primary"):
            with st.spinner("Running automated DataOps workflow..."):
                res = run_pipeline(trigger="dashboard_manual")
            st.success(f"Completed run_id={res['run_id']}")
        if st.button("Refresh Dashboard"):
            st.rerun()
    with col_info:
        st.info(
            "When Prefect Cloud (`python -m flows.churn_flow --serve`) or FastAPI (`uvicorn api.main:app`) is running, "
            "the pipeline automatically executes steps **1.3 (Preprocessing)** and **1.4 (EDA)** every **2 minutes** "
            "and logs every run below and to the Prefect Cloud dashboard."
        )

    logs = load_activity_logs(limit=100)
    if logs:
        logs_df = pd.DataFrame(logs)
        display_cols = [
            c for c in [
                "run_id", "trigger", "status", "started_at", "duration_seconds",
                "rows_processed", "missing_cells_before", "missing_cells_after",
                "encoded_features", "roc_auc", "accuracy",
            ]
            if c in logs_df.columns
        ]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Logged Runs", len(logs))
        m2.metric("Latest Trigger", str(logs[0].get("trigger", "-")))
        m3.metric("Latest Status", str(logs[0].get("status", "-")))
        m4.metric("Latest Duration (s)", str(logs[0].get("duration_seconds", "-")))

        st.markdown("### Pipeline Activity Log History")
        st.dataframe(logs_df[display_cols], use_container_width=True, hide_index=True)

        st.markdown("### Latest Run Step-by-Step Trace")
        st.dataframe(pd.DataFrame(logs[0].get("steps", [])), use_container_width=True, hide_index=True)
    else:
        st.warning("No DataOps runs logged yet. Click 'Trigger Scheduled Pipeline Run Now' or start the API server.")

    if LOG_FILE.exists():
        st.markdown("### Raw Log Tail (`artifacts/pipeline.log`)")
        tail = "\n".join(LOG_FILE.read_text(encoding="utf-8").splitlines()[-20:])
        st.code(tail, language="text")


elif page == "API Access & Testing":
    st.subheader("Sub-Objective 2: API Access, Live Inspection & Testing")
    api_base = st.text_input("FastAPI Base URL", value="http://localhost:8000").rstrip("/")

    endpoints = [
        ("Application Health", "/api/v1/health"),
        ("Application Details", "/api/v1/app/details"),
        ("Flow & 2-Min Schedule", "/api/v1/flow"),
        ("Deployment Details", "/api/v1/deployment"),
        ("Data Status", "/api/v1/data/status"),
        ("Preprocessing Summary", "/api/v1/preprocessing/summary"),
        ("EDA Summary", "/api/v1/eda/summary"),
        ("Model Metrics", "/api/v1/model/metrics"),
        ("Monitoring & Logs", "/api/v1/monitoring"),
    ]

    if st.button("Retrieve Application Details", type="primary"):
        results = {}
        with st.spinner("Calling CloudML APIs..."):
            for label, ep in endpoints:
                try:
                    t0 = perf_counter()
                    resp = requests.get(f"{api_base}{ep}", timeout=20)
                    elapsed_ms = round((perf_counter() - t0) * 1000, 2)
                    try:
                        body = resp.json()
                    except ValueError:
                        body = resp.text
                    results[label] = {
                        "endpoint": ep,
                        "method": "GET",
                        "status_code": resp.status_code,
                        "response_time_ms": elapsed_ms,
                        "success": resp.ok,
                        "response": body,
                    }
                except requests.exceptions.RequestException as exc:
                    results[label] = {
                        "endpoint": ep,
                        "method": "GET",
                        "status_code": "Connection Error",
                        "response_time_ms": None,
                        "success": False,
                        "response": str(exc),
                    }
        st.session_state["cloudml_api_results"] = results

    results = st.session_state.get("cloudml_api_results", {})
    if results:
        successful = sum(1 for item in results.values() if item["success"])
        total = len(results)

        st.markdown("### Application API Summary")
        m1, m2, m3 = st.columns(3)
        m1.metric("APIs Tested", total)
        m2.metric("Successful APIs", successful)
        m3.metric("Failed APIs", total - successful)

        st.markdown("### API Testing Results")
        test_table = pd.DataFrame([
            {
                "API Name": name,
                "Method": item["method"],
                "Endpoint": item["endpoint"],
                "HTTP Status": item["status_code"],
                "Result": "PASS" if item["success"] else "FAIL",
                "Response Time (ms)": item["response_time_ms"],
            }
            for name, item in results.items()
        ])
        st.dataframe(test_table, use_container_width=True, hide_index=True)

        st.markdown("### Retrieved Application Details")
        for label, item in results.items():
            expanded = item["endpoint"] in ["/api/v1/flow", "/api/v1/deployment", "/api/v1/app/details"]
            with st.expander(f"{label} — {item['method']} {item['endpoint']} | HTTP {item['status_code']}", expanded=expanded):
                st.write(f"**Endpoint:** `{api_base}{item['endpoint']}` | **Response Time:** `{item['response_time_ms']} ms`")
                if item["success"]:
                    st.success("API request completed successfully.")
                else:
                    st.error("API request failed.")
                st.json(item["response"])
    else:
        st.info("Click **Retrieve Application Details** to query live endpoints from the FastAPI service.")

    st.divider()
    st.markdown("### Pipeline API Testing")
    if st.button("Run Pipeline Through API"):
        try:
            with st.spinner("Executing pipeline via POST /api/v1/pipeline/run..."):
                resp = requests.post(f"{api_base}/api/v1/pipeline/run", timeout=180)
            st.write("**HTTP Status Code:**", resp.status_code)
            try:
                body = resp.json()
            except ValueError:
                body = resp.text
            if resp.ok:
                st.success("Pipeline API executed successfully.")
            else:
                st.error("Pipeline API execution failed.")
            st.json(body)
        except requests.exceptions.RequestException as exc:
            st.error(f"Pipeline API error: {exc}")

    st.divider()
    st.markdown("### REST API Documentation")
    st.markdown(f"[Open CloudML Swagger Documentation]({api_base}/docs)")
    st.code(
        """GET  /api/v1/health
GET  /api/v1/app/details
GET  /api/v1/flow
GET  /api/v1/deployment
GET  /api/v1/data/status
GET  /api/v1/preprocessing/summary
GET  /api/v1/eda/summary
GET  /api/v1/model/metrics
GET  /api/v1/monitoring
GET  /api/v1/logs
POST /api/v1/data/download-kaggle
POST /api/v1/pipeline/run
POST /api/v1/predict""",
        language="text",
    )
