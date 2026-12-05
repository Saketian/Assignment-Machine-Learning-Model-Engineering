"""Vectorised batch scoring CLI.

Usage:
  python -m src.serving.batch_predict --input data/Churn_Modelling.csv --output artifacts/preds.csv
"""
import argparse
import sys

import joblib
import pandas as pd

from src.config import ARTIFACT_DIR, FEATURES


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch churn scoring")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    raw = pd.read_csv(args.input)
    missing = [c for c in FEATURES if c not in raw.columns]
    if missing:
        sys.exit(f"Missing required columns: {missing}")

    pre = joblib.load(ARTIFACT_DIR / "preprocessor.joblib")
    model = joblib.load(ARTIFACT_DIR / "churn_model.joblib")
    probs = model.predict_proba(pre.transform(raw[FEATURES]).astype(float))[:, 1]

    ids = raw["CustomerId"] if "CustomerId" in raw.columns else raw.index
    pd.DataFrame({"CustomerId": ids, "Churn_Probability": probs.round(4),
                  "Churn_Prediction": (probs >= args.threshold).astype(int)}
                 ).to_csv(args.output, index=False)
    print(f"Scored {len(raw)} rows -> {args.output}")


if __name__ == "__main__":
    main()
