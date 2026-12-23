from pathlib import Path
import re
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
RAW_FILE = ROOT / "data" / "raw" / "Online Retail.xlsx"
OUT_FILE = ROOT / "data" / "processed" / "snapshots.csv"

# Train snapshots: Apr/May/Jun. Validation: Aug. Test: Oct.
# July and September are intentionally skipped to reduce overlap between
# adjacent 60-day outcome windows across evaluation partitions.
SNAPSHOTS = pd.to_datetime([
    "2011-04-01", "2011-05-01", "2011-06-01",
    "2011-08-01", "2011-10-01"
])
HISTORY_DAYS = 90
OUTCOME_DAYS = 60

def clean_transactions(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Download Online Retail.xlsx from the UCI dataset page and place it in data/raw/."
        )
    df = pd.read_excel(path, engine="openpyxl")
    required = {"InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required dataset columns: {sorted(missing)}")

    df["InvoiceNo"] = df["InvoiceNo"].astype(str)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["UnitPrice"] = pd.to_numeric(df["UnitPrice"], errors="coerce")
    # Remove cancelled invoices, returns/negative quantities, invalid dates and prices.
    df = df[
        ~df["InvoiceNo"].str.upper().str.startswith("C")
        & df["InvoiceDate"].notna()
        & df["StockCode"].notna()
        & df["Quantity"].gt(0)
        & df["UnitPrice"].gt(0)
    ].copy()
    df["StockCode"] = df["StockCode"].astype(str).str.strip()
    df["Description"] = df["Description"].fillna("Unknown product").astype(str).str.strip()
    df["line_revenue"] = df["Quantity"] * df["UnitPrice"]
    return df.sort_values("InvoiceDate")

def product_type_from_description(value: str) -> str:
    # Low-cardinality, static descriptor derived from product description.
    words = re.findall(r"[A-Za-z]+", str(value).upper())
    return words[0][:20] if words else "UNKNOWN"

def make_snapshots(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cutoff in SNAPSHOTS:
        history_start = cutoff - pd.Timedelta(days=HISTORY_DAYS)
        previous_start = cutoff - pd.Timedelta(days=2 * HISTORY_DAYS)
        hist = df[(df["InvoiceDate"] >= history_start) & (df["InvoiceDate"] < cutoff)]
        prev = df[(df["InvoiceDate"] >= previous_start) & (df["InvoiceDate"] < history_start)]
        future_end = cutoff + pd.Timedelta(days=OUTCOME_DAYS)
        future = df[(df["InvoiceDate"] >= cutoff) & (df["InvoiceDate"] < future_end)]

        if hist.empty:
            continue

        h = hist.groupby("StockCode").agg(
            qty_sold_90d=("Quantity", "sum"),
            invoice_count_90d=("InvoiceNo", "nunique"),
            active_days_90d=("InvoiceDate", lambda s: s.dt.date.nunique()),
            last_sale_date=("InvoiceDate", "max"),
            avg_unit_price_90d=("UnitPrice", "mean"),
            revenue_90d=("line_revenue", "sum"),
            product_description=("Description", "last"),
        )
        p = prev.groupby("StockCode")["Quantity"].sum().rename("qty_sold_previous_90d")
        f = future.groupby("StockCode")["Quantity"].sum().rename("future_qty")
        h = h.join(p, how="left").join(f, how="left")
        h["qty_sold_previous_90d"] = h["qty_sold_previous_90d"].fillna(0)
        h["future_qty"] = h["future_qty"].fillna(0)
        h["days_since_last_sale"] = (cutoff - h["last_sale_date"]).dt.days.clip(lower=0)
        h["sales_trend"] = h["qty_sold_90d"] / h["qty_sold_previous_90d"].replace(0, np.nan)
        h["sales_trend"] = h["sales_trend"].replace([np.inf, -np.inf], np.nan).fillna(
            h["qty_sold_90d"]
        )
        h["product_type"] = h["product_description"].map(product_type_from_description)
        h["slow_moving"] = (h["future_qty"] <= 0).astype(int)
        h["snapshot_date"] = cutoff
        rows.append(h.reset_index())

    if not rows:
        raise ValueError("No product snapshots were created. Check the dataset date range.")
    result = pd.concat(rows, ignore_index=True)
    feature_columns = [
        "snapshot_date", "StockCode", "qty_sold_90d", "invoice_count_90d",
        "active_days_90d", "days_since_last_sale", "avg_unit_price_90d",
        "revenue_90d", "qty_sold_previous_90d", "sales_trend",
        "product_type", "slow_moving"
    ]
    result = result[feature_columns]
    result.to_csv(OUT_FILE, index=False)
    print(f"Saved {len(result):,} product-snapshot rows to {OUT_FILE}")
    print("Class balance:")
    print(result["slow_moving"].value_counts(normalize=True).rename("share").round(3))
    print("Snapshot counts:")
    print(result.groupby("snapshot_date").size())
    return result

if __name__ == "__main__":
    transactions = clean_transactions(RAW_FILE)
    make_snapshots(transactions)
