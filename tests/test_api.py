from fastapi.testclient import TestClient

from api.fastapi_server import app


def test_health_and_home():
    with TestClient(app) as client:
        res_home = client.get("/")
        assert res_home.status_code == 200
        assert res_home.json()["service"] == "Agentic AI Credit Risk API"

        res_health = client.get("/health")
        assert res_health.status_code == 200
        assert res_health.json()["model_loaded"] is True


def test_predict_endpoint():
    payload = {
        "loan_amnt": 15000.0,
        "annual_inc": 75000.0,
        "dti": 18.5,
        "revol_util": 45.0,
        "installment": 480.0,
        "fico_range_low": 700,
        "fico_range_high": 704,
        "open_acc": 8,
        "revol_bal": 12000.0,
    }
    with TestClient(app) as client:
        res = client.post("/predict", json=payload)
        assert res.status_code == 200
        body = res.json()
        assert 0.0 <= body["pd_score"] <= 1.0
        assert body["stage"] in (1, 2, 3)
        assert body["ead"] == 15000.0
        assert body["ecl"] >= 0.0
