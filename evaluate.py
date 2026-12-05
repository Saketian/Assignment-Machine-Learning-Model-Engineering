"""Metric calculations, confusion matrices, PR / ROC curves, temporal check."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, auc,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score,
                             roc_curve)
from xgboost import XGBClassifier

from src.config import (ARTIFACT_DIR, FIG_DIR, SEED, TARGET_PRECISION)
from src.data_pipeline import (build_preprocessor, load_data, stratified_split,
                               temporal_split)


def recall_at_precision(y_true, probs, target=TARGET_PRECISION):
    """Highest recall achievable while precision >= target."""
    prec, rec, _ = precision_recall_curve(y_true, probs)
    ok = np.where(prec >= target)[0]
    if len(ok) == 0:
        return 0.0, None
    best = ok[np.argmax(rec[ok])]
    return float(rec[best]), float(prec[best])


def summarise(model, X, y) -> dict:
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= 0.5).astype(int)
    prec, rec, _ = precision_recall_curve(y, probs)
    r_at_p, _ = recall_at_precision(y, probs)
    return {
        "accuracy": round(accuracy_score(y, preds), 4),
        "precision": round(precision_score(y, preds), 4),
        "recall": round(recall_score(y, preds), 4),
        "macro_f1": round(f1_score(y, preds, average="macro"), 4),
        "roc_auc": round(roc_auc_score(y, probs), 4),
        "pr_auc": round(auc(rec, prec), 4),
        f"recall_at_precision_{int(TARGET_PRECISION*100)}": round(r_at_p, 4),
    }


def temporal_evaluation(df) -> dict:
    """Out-of-time check with a preprocessor fitted on the temporal train block only."""
    X_tr, X_te, y_tr, y_te = temporal_split(df)
    pre = build_preprocessor()
    Xtr = pre.fit_transform(X_tr).astype(float)
    Xte = pre.transform(X_te).astype(float)
    model = XGBClassifier(scale_pos_weight=(y_tr == 0).sum() / (y_tr == 1).sum(),
                          random_state=SEED, eval_metric="logloss").fit(Xtr, y_tr)
    probs = model.predict_proba(Xte)[:, 1]
    r, p = recall_at_precision(y_te, probs)
    prec, rec, _ = precision_recall_curve(y_te, probs)
    return {"train_rows": len(X_tr), "test_rows": len(X_te),
            "oot_churn_rate": round(float(y_te.mean()), 4),
            "recall_at_precision_50": round(r, 4),
            "achieved_precision": round(p, 4) if p else None,
            "pr_auc": round(auc(rec, prec), 4)}


def make_figures(df) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    pre = joblib.load(ARTIFACT_DIR / "preprocessor.joblib")
    xgb = joblib.load(ARTIFACT_DIR / "churn_model.joblib")
    base = joblib.load(ARTIFACT_DIR / "baseline_logreg.joblib")
    _, X_val, X_test, _, y_val, y_test = stratified_split(df)
    Xv = pre.transform(X_val).astype(float)

    pb, px = base.predict_proba(Xv)[:, 1], xgb.predict_proba(Xv)[:, 1]

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for p, lab, c, ls in [(pb, "Logistic Regression", "gray", "--"),
                          (px, "XGBoost", "#1f4e79", "-")]:
        fpr, tpr, _ = roc_curve(y_val, p)
        ax[0].plot(fpr, tpr, color=c, ls=ls, label=f"{lab} (AUC {auc(fpr, tpr):.3f})")
        pr, rc, _ = precision_recall_curve(y_val, p)
        ax[1].plot(rc, pr, color=c, ls=ls, label=f"{lab} (PR-AUC {auc(rc, pr):.3f})")
    ax[0].plot([0, 1], [0, 1], "k:", alpha=.4)
    ax[0].set(title="ROC curve (validation)", xlabel="False positive rate", ylabel="True positive rate")
    ax[1].axhline(TARGET_PRECISION, color="crimson", ls=":", lw=1, label="Precision = 0.50")
    ax[1].set(title="Precision-Recall curve (validation)", xlabel="Recall", ylabel="Precision")
    for a in ax:
        a.legend(loc="best", fontsize=8); a.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(FIG_DIR / "roc_pr.png", dpi=170); plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    for a, m, t, cm in [(ax[0], base, "Logistic Regression", "Blues"),
                        (ax[1], xgb, "XGBoost", "Oranges")]:
        ConfusionMatrixDisplay(confusion_matrix(y_val, m.predict(Xv)),
                               display_labels=["Stayed", "Exited"]).plot(
            ax=a, cmap=cm, colorbar=False, values_format="d")
        a.set_title(t); a.grid(False)
    plt.tight_layout(); plt.savefig(FIG_DIR / "confusion.png", dpi=170); plt.close()

    names = (pre.named_transformers_["num"].feature_names_in_.tolist()
             if hasattr(pre.named_transformers_["num"], "feature_names_in_") else [])
    names = pre.get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    imp = xgb.feature_importances_
    order = np.argsort(imp)
    plt.figure(figsize=(7, 4.2))
    plt.barh([names[i] for i in order], imp[order], color="#1f4e79")
    plt.title("XGBoost feature importance"); plt.xlabel("Importance")
    plt.tight_layout(); plt.savefig(FIG_DIR / "feature_importance.png", dpi=170); plt.close()


def main() -> None:
    df = load_data()
    make_figures(df)
    temporal = temporal_evaluation(df)
    out = json.loads((ARTIFACT_DIR / "metrics.json").read_text())
    out["temporal"] = temporal
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(temporal, indent=2))


if __name__ == "__main__":
    main()
