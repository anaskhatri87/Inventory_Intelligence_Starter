# Inventory Intelligence — Slow-Moving Sales Risk Prediction

A tabular machine-learning project that estimates whether a product with recent sales activity will have **zero positive sales in the following 60 days**.

> Scope: the UCI Online Retail dataset contains sales transactions, not warehouse stock-on-hand. This project predicts slow-moving sales risk as a proxy; it does not calculate physical inventory ageing, stock cover, or dead-stock value.

## 1. Dataset

Download **Online Retail.xlsx** from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/352/online-retail) and place it at:

`data/raw/Online Retail.xlsx`

The dataset contains 541,909 transaction rows from a UK online retailer, dated 1 December 2010 through 9 December 2011. Cite the dataset as:

Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33. License: CC BY 4.0.

## 2. Problem framing and leakage check

- **Target (`y`)**: `slow_moving = 1` when a product has no positive-quantity transaction during the 60 days after a snapshot; otherwise `0`.
- **Safe features (`X`)**: sales quantity, invoice count, active sales days, recency, average unit price, revenue, previous-period quantity, sales trend and a low-cardinality product-type descriptor. Every feature is calculated from the 90 days before the snapshot.
- **Rejected columns**: `InvoiceNo` and `CustomerID` are transaction/customer identifiers; `StockCode` is a product identifier excluded to reduce SKU memorization; future invoices, future quantities and future dates are label-only and never enter `X`.
- Cancelled invoices and non-positive quantities/prices are excluded from positive sales activity.

## 3. Leakage-aware evaluation

`train.py` uses chronological snapshot partitions:
- Train: 1 April, 1 May and 1 June 2011
- Validation: 1 August 2011
- Sealed test: 1 October 2011

July and September snapshots are skipped to reduce overlap between adjacent 60-day outcome windows. The split is performed before fitting any preprocessing. `SimpleImputer`, `OneHotEncoder` and `StandardScaler` are inside a `ColumnTransformer` and `Pipeline`, so they are fitted on training data only. The random state is fixed at 42 for estimators; chronological splitting is used instead of random splitting to respect time.

## 4. Models and metrics

A DummyClassifier baseline is compared with Logistic Regression, Decision Tree and Random Forest on the same validation snapshot. The winner is selected by validation F1 (recall is the tie-breaker). The threshold is 0.50.

Reported classification metrics: confusion matrix TN/FP/FN/TP, precision, recall, F1, accuracy and ROC-AUC when both classes exist. Test metrics are computed only after model selection.

## 5. Setup

Python 3.11 or 3.12 is recommended.

### Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If Python 3.12 is not installed, install it first or use an available supported Python 3.11/3.12 interpreter. Avoid Python preview versions for this coursework environment.

## 6. Run the project

```powershell
python prepare_data.py
python train.py
python predict.py
streamlit run app.py
```

The trained model is saved to `artifacts/best_model.joblib`. Validation comparison and sealed test metrics are saved in `artifacts/`.

## 7. Batch upload format

CSV columns must be:

```text
qty_sold_90d,invoice_count_90d,active_days_90d,days_since_last_sale,avg_unit_price_90d,revenue_90d,qty_sold_previous_90d,sales_trend,product_type
```

Invalid negative numeric inputs, impossible day counts and missing required fields are rejected before inference.

## 8. Limitations

- Historical UK gift-retail transactions may not represent Pakistan telecom distribution, seasonality or product lifecycles.
- The dataset has no on-hand stock, purchase orders, supplier lead times, warehouse locations or IMEI-level records.
- A no-sale period can be caused by seasonality, discontinued products, stockouts or low demand; the model cannot distinguish these causes.
- Performance can drift as products and customer behavior change.
- Predictions should be reviewed by inventory staff, not used for automatic purchasing, write-offs or employee performance decisions.
