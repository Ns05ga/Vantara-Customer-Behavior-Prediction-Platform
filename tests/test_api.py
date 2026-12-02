"""Integration tests for FastAPI prediction and metadata endpoints (PRD Section 13)."""
from fastapi.testclient import TestClient

from api.main import app


def test_health_and_metadata() -> None:
    """Verify /health and /metadata return 200 and valid model details."""
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        body = r_health.json()
        assert body["status"] == "healthy"
        assert body["persisted_customers"] > 0

        r_meta = client.get("/metadata")
        assert r_meta.status_code == 200
        assert "production_churn_model" in r_meta.json()


def test_single_customer_prediction() -> None:
    """Verify POST /predict validates schema and returns SHAP explanation."""
    payload = {
        "customer_id": 99999,
        "recency_days": 140.0,
        "frequency": 1,
        "monetary_total": 45.0,
        "historical_clv": 45.0,
        "monetary_avg": 45.0,
        "avg_basket_size": 3.0,
        "engagement_score": 18.5,
        "Country": "United Kingdom",
    }
    with TestClient(app) as client:
        resp = client.post("/predict", json=payload)
        assert resp.status_code == 200
        data = resp.json()
        assert data["customer_id"] == 99999
        assert 0.0 <= data["churn_probability"] <= 1.0
        assert len(data["plain_language_explanation"]) > 10
        assert len(data["top_drivers"]) > 0