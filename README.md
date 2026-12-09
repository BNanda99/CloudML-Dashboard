# CloudML — Customer Churn DataOps & API Platform

CloudML is an end-to-end Data Science and DataOps application covering Kaggle data ingestion, preprocessing, exploratory data analysis (EDA), Random Forest churn modeling, 2-minute automated orchestration via Prefect Cloud, a Streamlit dashboard, and FastAPI REST APIs.

## 1. Features

- Public Kaggle Telco Customer Churn dataset (`blastchar/telco-customer-churn`) downloaded automatically via the `kaggle` library.
- Preprocessing: data types inspection/coercion, summary statistics, median numeric missing-value imputation, duplicate removal, IQR outlier capping, and Min-Max `[0, 1]` normalization.
- Exploratory Data Analysis (EDA): Pearson & Spearman numeric correlations, Cramér's V categorical associations, feature binning (`tenure_group`, `monthly_charges_band`), one-hot encoding summary, Mutual Information & Random Forest feature importance, and univariate/bivariate charts.
- DataOps automation: Prefect flow (`flows/churn_flow.py`) scheduled every 2 minutes on Prefect Cloud with persistent run logs (`artifacts/activity_logs.jsonl` and `artifacts/pipeline.log`).
- FastAPI REST API (`/api/v1/*` + `/docs`) and interactive Streamlit dashboard (`app.py`).

## 2. Run Locally

```bash
cd CloudML
source .venv/bin/activate
```

### Start Prefect Cloud 2-minute flow (Terminal 1)
```bash
python -m flows.churn_flow --serve --interval 120
```

### Start FastAPI backend (Terminal 2)
```bash
ENABLE_DATAOPS_SCHEDULER=false uvicorn api.main:app --reload
```
*(Omit `ENABLE_DATAOPS_SCHEDULER=false` if running FastAPI standalone without Prefect Cloud so the built-in 2-minute scheduler handles runs.)*

### Start Streamlit dashboard (Terminal 3)
```bash
streamlit run app.py
```

- Dashboard: `http://localhost:8501`
- API docs: `http://localhost:8000/docs`
- Smoke test: `python scripts/smoke_test.py`

## 3. Project Structure

```text
CloudML/
├── api/
│   └── main.py          # FastAPI REST endpoints & optional 2-min scheduler
├── flows/
│   └── churn_flow.py    # Prefect Cloud flow & 2-min deployment (--serve)
├── scripts/
│   └── smoke_test.py    # API endpoint verification script
├── src/
│   ├── data.py          # Kaggle dataset ingestion
│   ├── pipeline.py      # Preprocessing & DataOps orchestrator
│   ├── eda.py           # Correlations, binning, encoding & feature importance
│   ├── model.py         # Random Forest training & inference
│   ├── logging_store.py # Activity log persistence (JSONL & pipeline.log)
│   └── scheduler.py     # Built-in 2-minute background scheduler
├── data/
│   ├── raw/             # Downloaded Kaggle CSV (created on first run)
│   └── processed/       # Cleaned & normalized CSVs (created on pipeline run)
├── artifacts/           # Trained model, EDA report & logs (created on pipeline run)
├── app.py               # Streamlit dashboard
├── requirements.txt
└── README.md
```
