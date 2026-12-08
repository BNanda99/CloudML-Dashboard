import requests

BASE = "http://localhost:8000"
GET_ENDPOINTS = [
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
]

for endpoint in GET_ENDPOINTS:
    response = requests.get(BASE + endpoint, timeout=20)
    print(f"GET {endpoint} -> {response.status_code} | {response.text[:220]}")
    response.raise_for_status()

sample_payload = {
    "customers": [
        {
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
            "TotalCharges": 900.0,
        }
    ]
}
pred_resp = requests.post(BASE + "/api/v1/predict", json=sample_payload, timeout=20)
print(f"POST /api/v1/predict -> {pred_resp.status_code} | {pred_resp.text[:220]}")
pred_resp.raise_for_status()
