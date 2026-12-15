
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"

MODEL_PATH = MODELS_DIR / "kmeans_model.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"


if not MODEL_PATH.exists() or not SCALER_PATH.exists():
    raise FileNotFoundError(
        "Не найдены файлы модели или масштабировщика в папке models"
    )

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


app = FastAPI(
    title="Customer Segmentation API",
    description="REST API для сегментации клиентов с помощью KMeans",
    version="1.0.0"
)


class CustomerData(BaseModel):
    annual_income: float = Field(
        gt=0,
        description="Годовой доход клиента в тысячах долларов"
    )
    spending_score: float = Field(
        ge=1,
        le=100,
        description="Оценка покупательской активности от 1 до 100"
    )


class PredictionResponse(BaseModel):
    cluster: int
    annual_income: float
    spending_score: float
    message: str


@app.get("/")
def root():
    return {
        "service": "Customer Segmentation API",
        "status": "running",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "scaler_loaded": scaler is not None
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: CustomerData):
    try:
        features = pd.DataFrame([{
            "Annual Income (k$)": customer.annual_income,
            "Spending Score (1-100)": customer.spending_score
        }])

        scaled_array = scaler.transform(features)

        scaled_features = pd.DataFrame(
            scaled_array,
            columns=features.columns
        )

        cluster = int(model.predict(scaled_features)[0])

        return PredictionResponse(
            cluster=cluster,
            annual_income=customer.annual_income,
            spending_score=customer.spending_score,
            message=f"Клиент отнесён к сегменту {cluster}"
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Ошибка сегментации: {str(error)}"
        )