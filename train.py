from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from pipeline import FEATURES, candidate_models, make_pipeline

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / "data" / "processed" / "snapshots.csv"
ARTIFACT_DIR = ROOT / "artifacts"
ARTIFACT_DIR.mkdir(exist_ok=True)
CUTOFF = 0.50

def metrics_for(model, X, y, threshold=CUTOFF):
    probabilities = model.predict_proba(X)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y, predictions)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, probabilities)) if y.nunique() == 2 else None,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "cutoff": threshold
    }

def main():
    if not DATA_FILE.exists():
        raise FileNotFoundError("Run python prepare_data.py first.")
    df = pd.read_csv(DATA_FILE, parse_dates=["snapshot_date"])
    # Time-based partitions; no random row split.
    train = df[df.snapshot_date <= "2011-06-01"].copy()
    valid = df[df.snapshot_date == "2011-08-01"].copy()
    test = df[df.snapshot_date == "2011-10-01"].copy()
    if min(len(train), len(valid), len(test)) == 0:
        raise ValueError("One of the chronological partitions is empty.")

    X_train, y_train = train[FEATURES], train["slow_moving"].astype(int)
    X_valid, y_valid = valid[FEATURES], valid["slow_moving"].astype(int)
    X_test, y_test = test[FEATURES], test["slow_moving"].astype(int)

    comparison = []
    fitted = {}
    for name, estimator in candidate_models().items():
        pipe = make_pipeline(estimator)
        pipe.fit(X_train, y_train)
        fitted[name] = pipe
        result = metrics_for(pipe, X_valid, y_valid)
        result["model"] = name
        comparison.append(result)

    comparison_df = pd.DataFrame(comparison).sort_values(
        ["f1", "recall"], ascending=False
    )
    comparison_df.to_csv(ARTIFACT_DIR / "validation_comparison.csv", index=False)
    print("\nVALIDATION MODEL COMPARISON")
    print(comparison_df.to_string(index=False))

    # Choose by validation F1; never choose using test performance.
    winner_name = comparison_df.iloc[0]["model"]
    winner = fitted[winner_name]
    test_metrics = metrics_for(winner, X_test, y_test)
    test_metrics["model"] = winner_name
    (ARTIFACT_DIR / "test_metrics.json").write_text(
        json.dumps(test_metrics, indent=2), encoding="utf-8"
    )
    test_probabilities = winner.predict_proba(X_test)[:, 1]
    test_predictions = (test_probabilities >= CUTOFF).astype(int)
    error_rows = test[["snapshot_date", "StockCode", "slow_moving"]].copy()
    error_rows["predicted_slow_moving"] = test_predictions
    error_rows["slow_moving_probability"] = test_probabilities
    error_rows["error_type"] = np.select(
        [
            (error_rows["slow_moving"] == 0) & (error_rows["predicted_slow_moving"] == 1),
            (error_rows["slow_moving"] == 1) & (error_rows["predicted_slow_moving"] == 0),
        ],
        ["False Positive", "False Negative"],
        default="Correct"
    )
    error_rows.to_csv(ARTIFACT_DIR / "test_predictions.csv", index=False)
    joblib.dump(winner, ARTIFACT_DIR / "best_model.joblib")

    print("\nSEALED TEST METRICS")
    print(json.dumps(test_metrics, indent=2))
    print("\nTEST CLASSIFICATION REPORT")
    print(classification_report(
        y_test, (winner.predict_proba(X_test)[:, 1] >= CUTOFF).astype(int),
        zero_division=0
    ))
    print(f"\nSaved winning model: {ARTIFACT_DIR / 'best_model.joblib'}")
    print(f"Winner selected on validation F1: {winner_name}")

if __name__ == "__main__":
    main()
