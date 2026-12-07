from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.getenv("MODEL_PATH", PROJECT_ROOT / "models" / "best_model.joblib"))
CLASS_LABELS = {0: "Not Returned", 1: "Returned"}
logger = logging.getLogger("product_return_api")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))


class PredictionInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    order_id: str
    product_category: str | None
    original_price_inr: float | None
    discount_amount_inr: float | None
    paid_price_inr: float | None
    promised_delivery_days: int | None
    actual_delivery_days: int | None
    historical_customer_rating: float | None
    previous_orders: int | None
    previous_returns: int | None
    payment_method: str | None


def load_model():
    if not MODEL_PATH.is_file():
        logger.warning("Model file is not available at %s", MODEL_PATH)
        return None
    return joblib.load(MODEL_PATH)


model = load_model()
app = FastAPI(title="E-Commerce Product Return Prediction", version="1.0.0")


@app.get("/health")
def health() -> dict:
    return {
        "service": "product-return-prediction-api",
        "status": "ok",
        "model_loaded": model is not None,
    }


@app.post("/predict")
def predict(request: PredictionInput) -> dict:
    if model is None:
        raise HTTPException(status_code=503, detail="Prediction model is not loaded")
    started = time.perf_counter()
    try:
        record = pd.DataFrame([request.model_dump()])
        prediction = int(model.predict(record)[0])
        probabilities = model.predict_proba(record)[0]
        probability_by_class = {
            CLASS_LABELS[int(class_id)]: float(probability)
            for class_id, probability in zip(model.classes_, probabilities)
        }
        elapsed_ms = (time.perf_counter() - started) * 1000
        logger.info(
            "Prediction completed order_id=%s predicted=%s latency_ms=%.2f",
            request.order_id,
            CLASS_LABELS[prediction],
            elapsed_ms,
        )
        return {
            "order_id": request.order_id,
            "predicted_class": CLASS_LABELS[prediction],
            "probabilities": probability_by_class,
            "latency_ms": round(elapsed_ms, 3),
        }
    except Exception as error:
        logger.exception("Prediction failed for order_id=%s", request.order_id)
        raise HTTPException(status_code=500, detail="Prediction failed") from error