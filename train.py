"""Model fitting and export: baseline Logistic Regression and XGBoost."""
import json

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.config import ARTIFACT_DIR, SEED
from src.data_pipeline import build_preprocessor, load_data, stratified_split
from src.evaluate import summarise


def main() -> None:
    df = load_data()
    X_train, X_val, X_test, y_train, y_val, y_test = stratified_split(df)

    # Leak-free: the preprocessor sees training rows only.
    preprocessor = build_preprocessor()
    Xtr = preprocessor.fit_transform(X_train).astype(float)
    Xva = preprocessor.transform(X_val).astype(float)
    Xte = preprocessor.transform(X_test).astype(float)

    neg, pos = int((y_train == 0).sum()), int((y_train == 1).sum())
    scale_pos_weight = neg / pos
    print(f"Imbalance ratio (neg/pos): {scale_pos_weight:.2f}")

    baseline = LogisticRegression(max_iter=1000, random_state=SEED,
                                  class_weight="balanced").fit(Xtr, y_train)
    xgb = XGBClassifier(scale_pos_weight=scale_pos_weight, random_state=SEED,
                        eval_metric="logloss").fit(Xtr, y_train)

    results = {
        "scale_pos_weight": round(scale_pos_weight, 4),
        "validation": {"baseline": summarise(baseline, Xva, y_val),
                       "xgboost": summarise(xgb, Xva, y_val)},
        "test": {"baseline": summarise(baseline, Xte, y_test),
                 "xgboost": summarise(xgb, Xte, y_test)},
    }

    # Baseline age histogram saved for PSI drift monitoring at serving time.
    edges = np.histogram_bin_edges(X_train["Age"].values, bins=10)
    counts, _ = np.histogram(X_train["Age"].values, bins=edges)
    results["age_baseline"] = {"bins": edges.tolist(),
                               "pcts": (counts / len(X_train)).tolist()}
    results["train_churn_rate"] = float(y_train.mean())

    ARTIFACT_DIR.mkdir(exist_ok=True)
    joblib.dump(preprocessor, ARTIFACT_DIR / "preprocessor.joblib")
    joblib.dump(xgb, ARTIFACT_DIR / "churn_model.joblib")
    joblib.dump(baseline, ARTIFACT_DIR / "baseline_logreg.joblib")
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({k: results[k] for k in ("validation", "test")}, indent=2))


if __name__ == "__main__":
    main()
