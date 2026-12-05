"""FastAPI online scoring service with PSI drift monitoring and Prometheus metrics.

Run:  uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
"""
import json
from collections import deque

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from prometheus_client import Counter, Gauge
from prometheus_fastapi_instrumentator import Instrumentator

from src.config import ARTIFACT_DIR, FEATURES
from src.serving.schemas import CustomerPayload, PredictionResponse

MODEL_VERSION = "1.0.0"
BUFFER_LIMIT = 1000
MIN_SAMPLES_FOR_PSI = 50

app = FastAPI(title="Churn Prediction API",
              description="XGBoost churn scorer with PSI drift tracking.",
              version=MODEL_VERSION)

try:
    preprocessor = joblib.load(ARTIFACT_DIR / "preprocessor.joblib")
    model = joblib.load(ARTIFACT_DIR / "churn_model.joblib")
    _meta = json.loads((ARTIFACT_DIR / "metrics.json").read_text())
    _baseline = _meta["age_baseline"]
    PRIOR_CHURN_RATE = round(_meta["train_churn_rate"], 4)
except Exception as exc:  # fail fast at start-up, not on the first request
    raise RuntimeError(f"Could not load model artifacts: {exc}")

EXPECTED_BINS = np.array(_baseline["bins"])
EXPECTED_PCTS = np.array(_baseline["pcts"])
RECENT_AGES: deque = deque(maxlen=BUFFER_LIMIT)

PRED_COUNTER = Counter("churn_predictions_total", "Predictions served", ["outcome"])
PSI_GAUGE = Gauge("model_psi_score", "Latest Age PSI vs training baseline")
Instrumentator().instrument(app).expose(app)


def compute_psi(actual_values) -> float:
    """PSI of live Age values against the training histogram."""
    counts, _ = np.histogram(np.clip(actual_values, EXPECTED_BINS[0], EXPECTED_BINS[-1]),
                             bins=EXPECTED_BINS)
    actual = np.maximum(counts / len(actual_values), 1e-4)
    expected = np.maximum(EXPECTED_PCTS, 1e-4)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True,
            "model_version": MODEL_VERSION, "buffered_samples": len(RECENT_AGES)}


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: CustomerPayload):
    try:
        row = pd.DataFrame([payload.model_dump()])[FEATURES]
        X = preprocessor.transform(row).astype(float)
        prob = float(model.predict_proba(X)[0, 1])
        pred = int(prob >= 0.5)
        RECENT_AGES.append(payload.Age)
        PRED_COUNTER.labels(outcome="exited" if pred else "stayed").inc()
        return PredictionResponse(churn_prediction=pred,
                                  churn_probability=round(prob, 4),
                                  model_version=MODEL_VERSION)
    except Exception:
        # Graceful degradation: serve the training churn prior instead of a 500,
        # and flag it so downstream consumers can tell it is not a model score.
        PRED_COUNTER.labels(outcome="fallback").inc()
        return PredictionResponse(churn_prediction=0,
                                  churn_probability=PRIOR_CHURN_RATE,
                                  model_version="fallback-prior")


@app.get("/monitor/psi")
def monitor_psi():
    n = len(RECENT_AGES)
    if n < MIN_SAMPLES_FOR_PSI:
        return {"status": "insufficient_data", "buffered_samples": n,
                "required": MIN_SAMPLES_FOR_PSI}
    psi = compute_psi(np.array(RECENT_AGES))
    PSI_GAUGE.set(psi)
    status = ("GREEN (stable)" if psi < 0.10 else
              "AMBER (moderate shift)" if psi < 0.25 else
              "RED (significant drift - retrain)")
    return {"analyzed_samples": n, "psi_score": round(psi, 5), "status": status}
