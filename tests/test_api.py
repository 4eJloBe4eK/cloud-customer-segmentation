
from fastapi.testclient import TestClient

from src.api import app


client = TestClient(app)


def test_root():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()["status"] == "running"


def test_health():
    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["scaler_loaded"] is True


def test_predict():
    response = client.post(
        "/predict",
        json={
            "annual_income": 85,
            "spending_score": 85
        }
    )

    assert response.status_code == 200

    data = response.json()

    assert data["cluster"] == 1
    assert data["annual_income"] == 85
    assert data["spending_score"] == 85


def test_predict_invalid_income():
    response = client.post(
        "/predict",
        json={
            "annual_income": -10,
            "spending_score": 85
        }
    )

    assert response.status_code == 422


def test_predict_invalid_spending_score():
    response = client.post(
        "/predict",
        json={
            "annual_income": 85,
            "spending_score": 150
        }
    )

    assert response.status_code == 422