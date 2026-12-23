import pandas as pd
import streamlit as st
from predict import predict
from pipeline import FEATURES, NUMERIC_FEATURES

st.set_page_config(page_title="Inventory Intelligence", page_icon="📦", layout="wide")
st.title("📦 Inventory Intelligence")
st.caption("AI-based product slow-moving sales risk screening")
st.info(
    "This educational model estimates whether a product may have zero sales "
    "in the next 60 days. It does not measure warehouse stock-on-hand."
)

with st.sidebar:
    st.header("Prediction settings")
    st.write("Model cutoff: 0.50")
    st.write("Outcome horizon: next 60 days")
    st.write("Feature history: previous 90 days")

tab1, tab2 = st.tabs(["Single product prediction", "Batch CSV prediction"])

with tab1:
    st.subheader("Enter recent product activity")
    with st.form("single_prediction"):
        c1, c2 = st.columns(2)
        with c1:
            qty = st.number_input("Quantity sold in last 90 days", min_value=0.0, value=8.0)
            invoices = st.number_input("Invoice count in last 90 days", min_value=0, value=3)
            active = st.number_input("Active sales days (0–90)", min_value=0, max_value=90, value=3)
            days = st.number_input("Days since last sale (0–90)", min_value=0, max_value=90, value=55)
            price = st.number_input("Average unit price", min_value=0.01, value=12.5)
        with c2:
            revenue = st.number_input("Revenue in last 90 days", min_value=0.0, value=100.0)
            prev_qty = st.number_input("Quantity sold in previous 90 days", min_value=0.0, value=20.0)
            trend = st.number_input("Sales trend ratio", min_value=0.0, value=0.4)
            product_type = st.text_input("Product type", value="GIFT")
        submitted = st.form_submit_button("Predict slow-moving risk", type="primary")
    if submitted:
        row = pd.DataFrame([{
            "qty_sold_90d": qty, "invoice_count_90d": invoices,
            "active_days_90d": active, "days_since_last_sale": days,
            "avg_unit_price_90d": price, "revenue_90d": revenue,
            "qty_sold_previous_90d": prev_qty, "sales_trend": trend,
            "product_type": product_type
        }])
        try:
            result = predict(row).iloc[0]
            st.metric("Slow-moving risk probability", f"{result.slow_moving_probability:.1%}")
            if result.prediction == 1:
                st.warning("Prediction: Slow-moving risk")
            else:
                st.success("Prediction: Normal movement")
        except Exception as exc:
            st.error(str(exc))

with tab2:
    st.subheader("Upload a batch of products")
    st.write("CSV must contain these exact feature columns:")
    st.code(", ".join(FEATURES))
    uploaded = st.file_uploader("Upload feature CSV", type=["csv"])
    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)
            st.write("Uploaded preview", batch.head())
            if st.button("Run batch predictions", type="primary"):
                results = predict(batch)
                st.success(f"Predictions completed for {len(results)} rows.")
                st.dataframe(results, use_container_width=True)
                st.download_button(
                    "Download predictions CSV",
                    results.to_csv(index=False).encode("utf-8"),
                    file_name="inventory_predictions.csv",
                    mime="text/csv"
                )
        except Exception as exc:
            st.error(f"Unable to process file: {exc}")

st.divider()
st.caption("Decision support only. Verify predictions with current stock records, supplier lead times and business context.")
