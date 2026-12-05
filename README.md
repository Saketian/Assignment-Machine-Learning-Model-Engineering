# Mini Production ML System: Bank Customer Churn Prediction

**Author:** Saket Kumar Sahu | **Student ID:** 2025em1200121
**Course:** Machine Learning Model Engineering (Graded Assignment 1), M.Sc. Data Science & AI, BITS Pilani

An end-to-end churn scoring system: leak-free preprocessing, a cost-sensitive XGBoost
model against a Logistic Regression baseline, serialized artifacts, a FastAPI online
service, a batch scoring CLI, latency profiling, PSI drift monitoring and Prometheus metrics.

## Results at a glance (held-out test set, 2,000 customers)

| Model | PR-AUC | Macro-F1 | ROC-AUC | Recall @ Precision 0.50 |
|---|---|---|---|---|
| Logistic Regression (baseline, class-weighted) | 0.468 | 0.647 | 0.778 | 0.487 |
| XGBoost (`scale_pos_weight` = 3.91) | **0.659** | **0.731** | **0.835** | **0.695** |

Out-of-time check (ordered split, preprocessor refit on the earlier block): Recall@Precision 0.50 = 0.763.
Single-record API latency p50 / p95 / p99 = 5.6 / 6.8 / 8.8 ms (through the full FastAPI stack).

## Repository layout

```
README.md  requirements.txt  .gitignore
data/Churn_Modelling.csv            # Kaggle bank churn data (10,000 rows, no nulls)
artifacts/                          # preprocessor.joblib, churn_model.joblib, baseline_logreg.joblib, metrics.json
src/
  config.py                         # paths, column lists, seed
  data_pipeline.py                  # ingestion, preprocessor, stratified + temporal split
  train.py                          # fit baseline + XGBoost, export artifacts
  evaluate.py                       # metrics, Recall@Precision, plots, temporal check
  serving/
    app.py                          # FastAPI service (/predict /health /monitor/psi /metrics)
    schemas.py                      # Pydantic request/response models
    batch_predict.py                # vectorised batch CLI
    benchmark.py                    # latency / throughput profiling
tests/                              # schema validation + inference integrity (20 tests)
notebooks/                          # original exploratory notebook
reports/                            # figures, benchmark.json, report builder
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Reproduce everything

```bash
python -m src.train          # fits models, writes artifacts/ and metrics.json
python -m src.evaluate       # figures in reports/figures + temporal evaluation
python -m pytest -q          # 20 tests
python -m src.serving.benchmark   # writes reports/benchmark.json
```

Seeds are fixed (`random_state=42`), so the numbers above are reproducible.

## Online serving

```bash
uvicorn src.serving.app:app --host 0.0.0.0 --port 8000
```

```bash
curl http://localhost:8000/health

curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "CreditScore": 619, "Geography": "France", "Gender": "Female", "Age": 42,
  "Tenure": 2, "Balance": 0, "NumOfProducts": 1, "HasCrCard": 1,
  "IsActiveMember": 1, "EstimatedSalary": 101348.88}'
# {"churn_prediction":1,"churn_probability":0.7723,"model_version":"1.0.0"}

curl http://localhost:8000/monitor/psi    # Age drift vs training baseline (needs >= 50 requests)
curl http://localhost:8000/metrics        # Prometheus scrape endpoint
```

Invalid payloads (out-of-range or unknown categories) return HTTP 422. If model inference itself
fails, the service returns the training churn prior (`model_version: "fallback-prior"`) instead of an error.

## Batch scoring

```bash
python -m src.serving.batch_predict --input data/Churn_Modelling.csv --output artifacts/predictions.csv
```

## Design notes and known limitations

- The preprocessor is fitted on the training split only; validation and test are transform-only.
- The dataset has no timestamp. The out-of-time check orders customers by Tenure then Age as a
  proxy, which is a weak substitute for a true calendar split.
- Threshold is the default 0.5; Recall@Precision shows the trade-off for other operating points.
- Drift monitoring tracks Age only, and the request buffer is in-process memory (single worker).
- Geography and Gender are model inputs; a real deployment would need a fairness and policy review.
