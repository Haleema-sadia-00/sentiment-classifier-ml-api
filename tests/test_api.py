from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_positive_prediction():
    response = client.post("/predict", json={"text": "Excellent app, very fast and easy"})
    assert response.status_code == 200
    assert response.json()["prediction"] == "Positive"


def test_negative_prediction():
    response = client.post("/predict", json={"text": "Worst service, very slow and difficult"})
    assert response.status_code == 200
    assert response.json()["prediction"] == "Negative"
