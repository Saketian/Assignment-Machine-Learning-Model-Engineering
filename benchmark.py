"""Empirical latency / throughput profiling.

Measures (1) batch throughput, (2) single-record in-process latency and
(3) end-to-end HTTP latency through the FastAPI stack (in-process test client).
Results are written to reports/benchmark.json.
"""
import json
import time

import joblib
import numpy as np
from fastapi.testclient import TestClient

from src.config import ARTIFACT_DIR, REPORT_DIR
from src.data_pipeline import load_data, stratified_split
from src.serving.app import app


def pct(a, q):
    return round(float(np.percentile(a, q)), 3)


def main(n_single: int = 500) -> None:
    pre = joblib.load(ARTIFACT_DIR / "preprocessor.joblib")
    model = joblib.load(ARTIFACT_DIR / "churn_model.joblib")
    _, _, X_test, _, _, _ = stratified_split(load_data())

    model.predict(pre.transform(X_test.iloc[:5]).astype(float))  # warm-up

    t0 = time.perf_counter()
    model.predict(pre.transform(X_test).astype(float))
    batch_s = time.perf_counter() - t0

    lat = []
    for i in range(n_single):
        row = X_test.iloc[[i % len(X_test)]]
        t = time.perf_counter()
        model.predict_proba(pre.transform(row).astype(float))
        lat.append((time.perf_counter() - t) * 1000)

    client = TestClient(app)
    http = []
    for i in range(n_single):
        payload = X_test.iloc[i % len(X_test)].to_dict()
        payload = {k: (v.item() if hasattr(v, "item") else v) for k, v in payload.items()}
        t = time.perf_counter()
        r = client.post("/predict", json=payload)
        http.append((time.perf_counter() - t) * 1000)
        assert r.status_code == 200, r.text

    out = {
        "batch_records": len(X_test),
        "batch_seconds": round(batch_s, 4),
        "batch_throughput_rps": round(len(X_test) / batch_s, 1),
        "single_inference_ms": {"p50": pct(lat, 50), "p95": pct(lat, 95), "p99": pct(lat, 99)},
        "http_endpoint_ms": {"p50": pct(http, 50), "p95": pct(http, 95), "p99": pct(http, 99)},
        "http_throughput_rps_sequential": round(1000 / float(np.mean(http)), 1),
        "n_single_requests": n_single,
    }
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / "benchmark.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
