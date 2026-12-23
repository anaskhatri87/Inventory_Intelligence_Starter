from pathlib import Path
import joblib
import pandas as pd
from pipeline import FEATURES, NUMERIC_FEATURES

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "best_model.joblib"
CUTOFF = 0.50

def validate_inputs(data: pd.DataFrame) -> pd.DataFrame:
    missing = set(FEATURES) - set(data.columns)
    if missing:
        raise ValueError(f"Missing required feature columns: {sorted(missing)}")
    clean = data[FEATURES].copy()
    for col in NUMERIC_FEATURES:
        clean[col] = pd.to_numeric(clean[col], errors="coerce")
        if clean[col].isna().any():
            raise ValueError(f"{col} must contain valid numeric values.")
        if (clean[col] < 0).any():
            raise ValueError(f"{col} cannot contain negative values.")
    if (clean["active_days_90d"] > 90).any():
        raise ValueError("active_days_90d cannot exceed 90.")
    if (clean["days_since_last_sale"] > 90).any():
        raise ValueError("days_since_last_sale cannot exceed 90.")
    if (clean["avg_unit_price_90d"] <= 0).any():
        raise ValueError("avg_unit_price_90d must be greater than zero.")
    clean["product_type"] = clean["product_type"].fillna("UNKNOWN").astype(str)
    if clean["product_type"].str.strip().eq("").any():
        raise ValueError("product_type cannot be blank.")
    return clean

def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run python train.py first.")
    return joblib.load(MODEL_PATH)

def predict(data: pd.DataFrame) -> pd.DataFrame:
    clean = validate_inputs(data)  # Reject invalid rows BEFORE inference.
    model = load_model()
    probabilities = model.predict_proba(clean)[:, 1]
    result = clean.copy()
    result["slow_moving_probability"] = probabilities
    result["prediction"] = (probabilities >= CUTOFF).astype(int)
    result["risk_label"] = result["prediction"].map({
        0: "Normal movement", 1: "Slow-moving risk"
    })
    return result

if __name__ == "__main__":
    sample = pd.DataFrame([{
        "qty_sold_90d": 8, "invoice_count_90d": 3, "active_days_90d": 3,
        "days_since_last_sale": 55, "avg_unit_price_90d": 12.5,
        "revenue_90d": 100, "qty_sold_previous_90d": 20,
        "sales_trend": 0.4, "product_type": "GIFT"
    }])
    print(predict(sample).to_string(index=False))
