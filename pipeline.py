import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier

NUMERIC_FEATURES = [
    "qty_sold_90d", "invoice_count_90d", "active_days_90d",
    "days_since_last_sale", "avg_unit_price_90d", "revenue_90d",
    "qty_sold_previous_90d", "sales_trend"
]
CATEGORICAL_FEATURES = ["product_type"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

def make_preprocessor():
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer([
        ("numeric", numeric, NUMERIC_FEATURES),
        ("categorical", categorical, CATEGORICAL_FEATURES)
    ])

def candidate_models():
    return {
        "Dummy baseline": DummyClassifier(strategy="prior"),
        "Logistic Regression": LogisticRegression(
            max_iter=1500, class_weight="balanced", random_state=42
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=6, min_samples_leaf=10, class_weight="balanced", random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, max_depth=10, min_samples_leaf=5,
            class_weight="balanced", random_state=42, n_jobs=-1
        )
    }

def make_pipeline(model):
    from sklearn.pipeline import Pipeline
    return Pipeline([
        ("preprocessor", make_preprocessor()),
        ("model", model)
    ])
