# CloudML — AWS-oriented Customer Churn Prediction Platform

CloudML is an end-to-end demonstration application covering data ingestion, validation and cleansing, EDA, model training, prediction APIs and monitoring.

## 1. Features

- Public Kaggle Telco Customer Churn dataset (`blastchar/telco-customer-churn`, 7,043 rows) downloaded via the official `kaggle` library (with offline synthetic fallback).
- CSV ingestion, schema/dtypes inspection, and quality checks.
- Numeric median missing-value imputation, duplicate removal, IQR outlier capping, and Min-Max `[0, 1]` normalization.
- Exploratory data analysis: Pearson/Spearman numeric correlations, Cramér's V categorical associations, feature binning, one-hot encoding summary, Mutual Information & Random Forest feature importance, and univariate/bivariate charts.
- Scikit-learn Random Forest classification pipeline with accuracy, precision, recall, F1, and ROC-AUC metrics.
- FastAPI REST endpoints (`/api/v1/app/details`, `/api/v1/flow`, `/api/v1/deployment`, `/api/v1/preprocessing/summary`, `/api/v1/eda/summary`, `/api/v1/model/metrics`, `/api/v1/monitoring`, `/api/v1/logs`, `/api/v1/predict`) with interactive Swagger documentation.
- Streamlit dashboard with dedicated Ingestion & Preprocessing, EDA, DataOps 2-Minute Schedule Logs, and API Explorer views.
- Automated 2-minute DataOps scheduler (built-in FastAPI lifespan scheduler + Prefect flow `--serve` + AWS EventBridge `rate(2 minutes)` in SAM template) with persistent JSONL & log file tracking.
- MLflow dependency included for optional experiment tracking.
- Docker and AWS SAM deployment starter.

> Dataset notice: the included demo data is synthetic and intended for learning and demonstration. It is not real customer data and model scores are not evidence of production performance.

## 2. Architecture

```text
CSV / external source
        |
        v
Data ingestion (src/data.py)
        |
        v
Validation & cleansing (src/pipeline.py)
        |
        +----> EDA dashboard (Streamlit)
        |
        v
Feature preprocessing + Random Forest (src/model.py)
        |
        +----> Model artifact + metrics (artifacts/)
        |
        v
FastAPI REST API (/api/v1/*)
        |
        v
Monitoring report + Prefect orchestration
```

AWS target mapping:
- S3: optional persistence for raw/processed data, model and reports when `S3_BUCKET` is configured
- Lambda: serverless inference or pipeline trigger
- API Gateway: HTTPS API entry point
- DynamoDB: optional prediction audit metadata when `DYNAMODB_TABLE` is configured
- CloudWatch: logs, metrics and alarms
- Optional ECS/Fargate: continuously running Streamlit dashboard/API
- Optional Step Functions or Prefect: orchestrate longer-running jobs

## 3. Run locally

Python 3.11 is recommended.

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows
# .venv\Scripts\activate

pip install -r requirements.txt
python -c "from src.data import ensure_dataset; ensure_dataset()"
python -m src.pipeline
```

Open two terminals:

```bash
uvicorn api.main:app --reload
```

```bash
streamlit run app.py
```

Dashboard: http://localhost:8501  
API docs: http://localhost:8000/docs  
Health: http://localhost:8000/api/v1/health

## 4. API examples

### Check health
```bash
curl http://localhost:8000/api/v1/health
```

### Check dataset
```bash
curl http://localhost:8000/api/v1/data/status
```

### Run pipeline and train model
```bash
curl -X POST http://localhost:8000/api/v1/pipeline/run
```

### Get EDA summary
```bash
curl http://localhost:8000/api/v1/eda/summary
```

### Get model metrics
```bash
curl http://localhost:8000/api/v1/model/metrics
```

### Predict churn
```bash
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d '{
    "customers": [{
      "gender": "Female",
      "SeniorCitizen": 0,
      "Partner": "Yes",
      "Dependents": "No",
      "tenure": 12,
      "PhoneService": "Yes",
      "MultipleLines": "No",
      "InternetService": "Fiber optic",
      "OnlineSecurity": "No",
      "OnlineBackup": "Yes",
      "DeviceProtection": "No",
      "TechSupport": "No",
      "StreamingTV": "Yes",
      "StreamingMovies": "Yes",
      "Contract": "Month-to-month",
      "PaperlessBilling": "Yes",
      "PaymentMethod": "Electronic check",
      "MonthlyCharges": 75.0,
      "TotalCharges": 900.0
    }]
  }'
```

### Monitoring
```bash
curl http://localhost:8000/api/v1/monitoring
```

## 5. Experiment tracking with MLflow

Training runs are logged to the local MLflow tracking store under the `CloudML-Customer-Churn` experiment. Start the UI with:

```bash
mlflow ui --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000 to inspect run parameters and evaluation metrics. Set `MLFLOW_TRACKING_URI` to use a remote tracking server.

## 6. Prefect orchestration

```bash
python -m flows.churn_flow
```

The flow wraps the full pipeline in a Prefect task with two retries and a 10-second retry delay. For scheduled execution, create a Prefect deployment using your preferred work pool and schedule.

## 7. Docker

```bash
docker compose up --build
```

Dashboard: http://localhost:8501  
API docs: http://localhost:8000/docs

## 8. AWS deployment approach

For a practical AWS deployment:
1. Create a private S3 bucket for raw data, processed data and versioned model artifacts.
2. Run data preparation and training as a scheduled container job (ECS/Fargate or AWS Batch). Training is not ideal for a short-timeout Lambda function.
3. Store the trained model artifact in S3 with versioning enabled.
4. Deploy FastAPI inference behind API Gateway + Lambda for small models, or ECS/Fargate for larger dependencies/longer requests.
5. Store prediction audit metadata in DynamoDB.
6. Send application logs and custom metrics to CloudWatch.
7. Protect endpoints with Cognito/JWT or IAM, TLS, throttling and least-privilege IAM roles.

The `aws/template.yaml` file is a starter template. The application includes optional S3 artifact persistence and DynamoDB prediction auditing, enabled through `S3_BUCKET` and `DYNAMODB_TABLE`. Review `aws/README.md` before deploying; it requires packaging and security configuration.

## 9. Monitoring and production considerations

Current demo monitoring records:
- Row counts and duplicate counts
- Missing-value counts before/after cleansing
- Training/test row counts
- Model quality metrics and confusion matrix

Before production, add:
- Data schema and freshness expectations
- Feature and prediction drift monitoring
- Model performance monitoring once labels arrive
- Structured logs, trace IDs, alert thresholds and dashboards
- Authentication, authorization, secrets management and encryption
- Unit/integration tests, CI/CD and model approval gates

## 10. Project structure

```text
CloudML/
├── app.py
├── api/
│   └── main.py
├── aws/
│   ├── README.md
│   └── template.yaml
├── flows/
│   └── churn_flow.py
├── src/
│   ├── data.py
│   ├── model.py
│   └── pipeline.py
├── data/raw/
├── artifacts/
├── Dockerfile
├── docker-compose.yml
├── lambda_handler.py
├── requirements.txt
└── README.md
```

## 11. Academic demonstration sequence

1. Launch the Streamlit dashboard.
2. Show the ingested customer dataset and missing values.
3. Run the preprocessing pipeline.
4. Explain missing-value imputation, duplicate removal and outlier capping.
5. Explore churn distributions and contract-level churn.
6. Train the Random Forest model and explain evaluation metrics.
7. Open `/docs` and execute the prediction endpoint.
8. Show the monitoring report and discuss AWS deployment mapping.

## Disclaimer
This is an educational prototype using synthetic data. It is not production-hardened and must not be used for real customer decisions without validation, privacy review, security controls, fairness testing and operational approval.
