# Model Card — Inventory Intelligence

## Model overview

**Name:** Inventory Intelligence — Slow-Moving Sales Risk Classifier  
**Task:** Binary classification  
**Target:** `slow_moving = 1` if a product has no positive sales transaction in the 60 days following a snapshot; otherwise `0`.  
**Prediction unit:** Product × snapshot date  
**Chosen threshold:** 0.50  
**Model selection:** Highest validation F1; recall breaks ties.

## Intended use

Educational demonstration and decision support for prioritizing products for human review. It can help analysts identify products with weak recent sales activity in a transaction-history dataset.

## Out-of-scope use

Do not use this model as a direct measure of warehouse ageing, current stock value, stock-on-hand, replenishment quantity, supplier performance, or product obsolescence. It must not automatically trigger purchasing, discounting, disposal or write-off decisions.

## Dataset

UCI Online Retail, 541,909 transaction rows from a UK-based online retailer covering 1 December 2010 to 9 December 2011. Dataset DOI: https://doi.org/10.24432/C5BW33. License: CC BY 4.0.

The dataset has transaction fields such as invoice number, stock code, description, quantity, invoice date, unit price, customer ID and country. It does not provide physical inventory balances.

## Features and leakage controls

Features are calculated using only the 90 days before each snapshot:
- `qty_sold_90d`
- `invoice_count_90d`
- `active_days_90d`
- `days_since_last_sale`
- `avg_unit_price_90d`
- `revenue_90d`
- `qty_sold_previous_90d`
- `sales_trend`
- `product_type`

Rejected fields include invoice and customer identifiers, stock code, and all future transaction information. The target is derived from the next 60 days and is never included in the input features. Preprocessing is fitted within a scikit-learn Pipeline using training data only.

## Evaluation protocol

Chronological split:
- Training snapshots: April, May and June 2011
- Validation snapshot: August 2011
- Test snapshot: October 2011

July and September are omitted as temporal gaps to reduce overlap between outcome windows across partitions. Models compared on the same validation split: DummyClassifier, Logistic Regression, Decision Tree and Random Forest. Selection is based on validation F1; threshold is 0.50.

Run `python train.py` to generate the actual comparison and test metrics. The numeric results are intentionally not pre-filled: they must come from the executed training run, not invented estimates.

## Metrics to report

Copy the generated values from `artifacts/test_metrics.json` into this section after training:
- Accuracy: [fill from test_metrics.json]
- Precision: [fill from test_metrics.json]
- Recall: [fill from test_metrics.json]
- F1: [fill from test_metrics.json]
- ROC-AUC: [fill from test_metrics.json]
- Confusion matrix: TN [ ], FP [ ], FN [ ], TP [ ]
- Winning model: [fill from test_metrics.json]

## Error analysis

After training, inspect false positives and false negatives on the test snapshot. A false positive is a product flagged as slow-moving that records sales in the next 60 days. A false negative is a product predicted normal that records no sales in the next 60 days. Select two real examples from the test predictions and explain their business context. Do not invent examples or claim the model made specific errors until the run output has been inspected.

## Fairness, limitations and monitoring

This is a product-level model, not a people-scoring model. Still, performance may vary across product types, price bands and sales-volume groups. Compare precision/recall across these groups where sample sizes permit. Sparse products and rare product types may have unstable predictions. Monitor class balance, input distributions, precision and recall over time, and retrain only with a fresh time-aware evaluation.

The dataset is from a UK online gift retailer and is old. It may not generalize to Pakistani telecom inventory, modern retail, or a different supply chain. It has no stock-on-hand or stockout indicators, so zero sales does not necessarily mean low demand.

## Example of when NOT to use ML

Do not use this model to decide whether to write off a batch of smartphones in a Karachi warehouse. That decision requires current physical stock, IMEI-level sales, stock age, purchase cost, returns, allocations, promotions and supply constraints, none of which are available in this dataset.
