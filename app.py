import streamlit as st
from predict import predict_churn
import os

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊")

st.title("📊 Customer Churn Predictor")
st.markdown("Predict whether a customer is likely to churn using Machine Learning.")

st.sidebar.header("Enter Customer Details")

age = st.sidebar.slider("Age", 18, 70, 35)
tenure_months = st.sidebar.slider("Tenure (months)", 1, 72, 12)
monthly_charges = st.sidebar.slider("Monthly Charges ($)", 20, 120, 65)
total_charges = st.sidebar.slider("Total Charges ($)", 100, 8000, 1500)
num_products = st.sidebar.slider("Number of Products", 1, 4, 2)
has_internet = st.sidebar.selectbox("Has Internet?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
has_phone = st.sidebar.selectbox("Has Phone?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
contract_type = st.sidebar.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
payment_method = st.sidebar.selectbox("Payment Method", ["Credit card", "Bank transfer", "Electronic check"])

if st.button("🔍 Predict Churn"):
    if not os.path.exists("model/churn_model.pkl"):
        st.error("Model not found! Please run train_model.py first.")
    else:
        prediction, probability = predict_churn(
            age, tenure_months, monthly_charges, total_charges,
            num_products, has_internet, has_phone, contract_type, payment_method
        )
        st.subheader("Prediction Result")
        if prediction == 1:
            st.error(f"⚠️ This customer is likely to CHURN! (Probability: {probability:.0%})")
        else:
            st.success(f"✅ This customer is NOT likely to churn. (Probability: {probability:.0%})")