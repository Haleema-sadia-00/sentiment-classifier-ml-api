"""FastAPI service for sentiment prediction."""
from pathlib import Path

import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
model = joblib.load(ROOT / "models" / "sentiment_model.joblib")

app = FastAPI(title="Sentiment Classifier API", version="1.0.0")


class PredictRequest(BaseModel):
    text: str = Field(min_length=1, examples=["Excellent app, very fast"])


class PredictResponse(BaseModel):
    text: str
    prediction: str
    confidence: float


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest) -> PredictResponse:
    text = request.text.lower().strip()
    prediction = str(model.predict([text])[0])
    probabilities = model.predict_proba([text])[0]
    confidence = float(max(probabilities))
    return PredictResponse(text=request.text, prediction=prediction, confidence=round(confidence, 4))
