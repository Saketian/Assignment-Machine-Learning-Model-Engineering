import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.config import ARTIFACT_DIR, FEATURES
from src.data_pipeline import build_preprocessor, load_data, stratified_split, temporal_split
from src.serving.app import app, compute_psi

client = TestClient(app)
VALID = dict(CreditScore=650, Geography="France", Gender="Female", Age=40,
             Tenure=5, Balance=50000.0, NumOfProducts=2, HasCrCard=1,
             IsActiveMember=1, EstimatedSalary=70000.0)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True


def test_predict_returns_valid_probability():
    r = client.post("/predict", json=VALID)
    body = r.json()
    assert r.status_code == 200
    assert 0.0 <= body["churn_probability"] <= 1.0
    assert body["churn_prediction"] in (0, 1)


def test_predict_rejects_bad_input():
    assert client.post("/predict", json={**VALID, "Age": 3}).status_code == 422


def test_api_matches_offline_scoring():
    pre = joblib.load(ARTIFACT_DIR / "preprocessor.joblib")
    model = joblib.load(ARTIFACT_DIR / "churn_model.joblib")
    offline = model.predict_proba(pre.transform(pd.DataFrame([VALID])[FEATURES]).astype(float))[0, 1]
    online = client.post("/predict", json=VALID).json()["churn_probability"]
    assert online == pytest.approx(offline, abs=1e-4)


def test_preprocessor_survives_nulls_and_unseen_categories():
    pre = joblib.load(ARTIFACT_DIR / "preprocessor.joblib")
    odd = pd.DataFrame([{**VALID, "Geography": "Moon_Base", "Balance": np.nan,
                         "HasCrCard": np.nan}])[FEATURES]
    assert np.isfinite(pre.transform(odd).astype(float)).all()


def test_split_is_stratified_and_disjoint():
    X_tr, X_va, X_te, y_tr, y_va, y_te = stratified_split(load_data())
    assert (len(X_tr), len(X_va), len(X_te)) == (6000, 2000, 2000)
    assert not set(X_tr.index) & set(X_te.index)
    assert not set(X_tr.index) & set(X_va.index)
    assert abs(y_tr.mean() - y_te.mean()) < 0.01


def test_preprocessor_fit_uses_training_rows_only():
    X_tr, _, X_te, _, _, _ = stratified_split(load_data())
    pre = build_preprocessor().fit(X_tr)
    scaler = pre.named_transformers_["num"].named_steps["scaler"]
    assert scaler.n_samples_seen_ == len(X_tr)


def test_temporal_split_is_ordered():
    X_tr, X_te, _, _ = temporal_split(load_data())
    assert (X_tr["Tenure"].max() <= X_te["Tenure"].min())


def test_psi_zero_on_identical_and_large_on_shift():
    X_tr, *_ = stratified_split(load_data())
    assert compute_psi(X_tr["Age"].values) < 0.01
    assert compute_psi(np.full(500, 70)) > 0.25


def test_fallback_prior_when_model_fails(monkeypatch):
    import src.serving.app as serving

    def boom(_):
        raise RuntimeError("simulated model failure")

    monkeypatch.setattr(serving.model, "predict_proba", boom)
    body = client.post("/predict", json=VALID).json()
    assert body["model_version"] == "fallback-prior"
    assert body["churn_probability"] == pytest.approx(serving.PRIOR_CHURN_RATE)
