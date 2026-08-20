from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from credit_card_default_pipeline import (
    build_feature_engineering,
    load_dataset,
    prepare_model_data,
)

DATASET_PATH = Path(__file__).resolve().parent / "default of credit card clients.csv"
MODEL_PATH = Path(__file__).resolve().parent / "credit_card_default_model.joblib"


st.set_page_config(page_title="Credit Risk App", page_icon="🏦", layout="wide")


CSS = """
<style>
    .main {
        background: linear-gradient(135deg, #f4f7fb 0%, #edf4ff 100%);
    }
    .stApp {
        background: linear-gradient(135deg, #f8fbff 0%, #eef6ff 100%);
    }
    .title {
        font-size: 2.7rem; font-weight: 700; color: #0b1f3a; margin-bottom: 0.2rem;
    }
    .subtitle {
        font-size: 1.05rem; color: #495d7a; margin-bottom: 1rem;
    }
    .risk-box {
        padding: 1.3rem; border-radius: 18px; text-align: center; font-size: 1.4rem; font-weight: 700;
        box-shadow: 0 10px 25px rgba(13, 38, 76, 0.08);
    }
    .metric-card {
        background: white; border-radius: 16px; padding: 0.9rem 1rem; box-shadow: 0 8px 18px rgba(0,0,0,0.05);
    }
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


def train_best_model():
    df = load_dataset(DATASET_PATH)
    X_train, X_test, y_train, y_test, models = prepare_model_data(df)

    model_scores = []
    for model_name, model in models.items():
        model.fit(X_train, y_train)
        prob = model.predict_proba(X_test)[:, 1]
        model_scores.append((model_name, roc_auc_score(y_test, prob), model))

    _, _, best_model = sorted(model_scores, key=lambda x: x[1], reverse=True)[0]
    joblib.dump({"model": best_model, "feature_columns": X_train.columns.tolist()}, MODEL_PATH)
    return best_model, X_train.columns.tolist()


@st.cache_resource
def get_model_and_columns():
    if MODEL_PATH.exists():
        bundle = joblib.load(MODEL_PATH)
        return bundle["model"], bundle["feature_columns"]
    return train_best_model()


def prepare_customer_data(raw_values):
    customer_df = pd.DataFrame([raw_values])

    for col in [
        "ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE", "PAY_1", "PAY_2", "PAY_3",
        "PAY_4", "PAY_5", "PAY_6", "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4",
        "BILL_AMT5", "BILL_AMT6", "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
    ]:
        if col not in customer_df.columns:
            customer_df[col] = 0

    customer_df = customer_df[[
        "ID", "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE", "PAY_1", "PAY_2", "PAY_3",
        "PAY_4", "PAY_5", "PAY_6", "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4",
        "BILL_AMT5", "BILL_AMT6", "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
    ]]

    customer_df = build_feature_engineering(customer_df)
    customer_df = customer_df.drop(columns=["default.payment.next.month"], errors="ignore")
    customer_df = customer_df.drop(columns=["ID"], errors="ignore")
    return customer_df


st.markdown('<div class="title">🏦 Credit Card Default Risk Dashboard</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">AI-based default prediction using behavioral repayment, billing, and payment history.</div>', unsafe_allow_html=True)

model, feature_columns = get_model_and_columns()

with st.sidebar:
    st.header("Customer Profile")
    limit_bal = st.number_input("Credit Limit (LIMIT_BAL)", min_value=0, value=200000, step=1000)
    sex = st.selectbox("Sex", [1, 2], index=0)
    education = st.selectbox("Education", [1, 2, 3, 4], index=1)
    marriage = st.selectbox("Marriage", [0, 1, 2, 3], index=1)
    age = st.number_input("Age", min_value=18, max_value=100, value=35)

    st.markdown("---")
    st.subheader("Repayment Status")
    pay_1 = st.slider("PAY_1", -2, 8, 0)
    pay_2 = st.slider("PAY_2", -2, 8, 0)
    pay_3 = st.slider("PAY_3", -2, 8, 0)
    pay_4 = st.slider("PAY_4", -2, 8, 0)
    pay_5 = st.slider("PAY_5", -2, 8, 0)
    pay_6 = st.slider("PAY_6", -2, 8, 0)

    st.markdown("---")
    st.subheader("Billing & Payment")
    bill_amt_1 = st.number_input("BILL_AMT1", value=30000, step=1000)
    bill_amt_2 = st.number_input("BILL_AMT2", value=25000, step=1000)
    bill_amt_3 = st.number_input("BILL_AMT3", value=23000, step=1000)
    bill_amt_4 = st.number_input("BILL_AMT4", value=22000, step=1000)
    bill_amt_5 = st.number_input("BILL_AMT5", value=21000, step=1000)
    bill_amt_6 = st.number_input("BILL_AMT6", value=20000, step=1000)

    payment_1 = st.number_input("PAY_AMT1", value=2000, step=100)
    payment_2 = st.number_input("PAY_AMT2", value=2000, step=100)
    payment_3 = st.number_input("PAY_AMT3", value=2500, step=100)
    payment_4 = st.number_input("PAY_AMT4", value=2200, step=100)
    payment_5 = st.number_input("PAY_AMT5", value=2000, step=100)
    payment_6 = st.number_input("PAY_AMT6", value=2500, step=100)

    submitted = st.button("Predict Default Risk", use_container_width=True)

if submitted:
    raw_values = {
        "ID": 1,
        "LIMIT_BAL": float(limit_bal),
        "SEX": int(sex),
        "EDUCATION": int(education),
        "MARRIAGE": int(marriage),
        "AGE": int(age),
        "PAY_1": int(pay_1),
        "PAY_2": int(pay_2),
        "PAY_3": int(pay_3),
        "PAY_4": int(pay_4),
        "PAY_5": int(pay_5),
        "PAY_6": int(pay_6),
        "BILL_AMT1": float(bill_amt_1),
        "BILL_AMT2": float(bill_amt_2),
        "BILL_AMT3": float(bill_amt_3),
        "BILL_AMT4": float(bill_amt_4),
        "BILL_AMT5": float(bill_amt_5),
        "BILL_AMT6": float(bill_amt_6),
        "PAY_AMT1": float(payment_1),
        "PAY_AMT2": float(payment_2),
        "PAY_AMT3": float(payment_3),
        "PAY_AMT4": float(payment_4),
        "PAY_AMT5": float(payment_5),
        "PAY_AMT6": float(payment_6),
    }

    customer_df = prepare_customer_data(raw_values)
    customer_df = customer_df.reindex(columns=feature_columns, fill_value=0)
    prediction = model.predict(customer_df)[0]
    probability = model.predict_proba(customer_df)[0][1]

    if probability < 0.30:
        label = "LOW RISK"
        color = "#2e7d32"
        accent = "#e8f5e9"
    elif probability < 0.60:
        label = "MEDIUM RISK"
        color = "#f9a825"
        accent = "#fff8e1"
    else:
        label = "HIGH RISK"
        color = "#d32f2f"
        accent = "#fdecea"

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown(f"<div class='metric-card'><b>Risk Band</b><br><span style='color:{color};font-size:1.5rem'>{label}</span></div>", unsafe_allow_html=True)
    with col2:
        st.markdown(f"<div class='metric-card'><b>Default Probability</b><br><span style='font-size:1.7rem'>{probability:.2%}</span></div>", unsafe_allow_html=True)
    with col3:
        st.markdown(f"<div class='metric-card'><b>Decision</b><br><span style='font-size:1.4rem'>{'DEFAULT' if prediction == 1 else 'NO DEFAULT'}</span></div>", unsafe_allow_html=True)

    st.markdown(f"<div class='risk-box' style='background:{accent}; color:{color};'> {label} - {probability:.2%} default probability </div>", unsafe_allow_html=True)

    st.markdown("### Risk Drivers")
    risk_notes = []
    if pay_1 > 2 or pay_2 > 2 or pay_3 > 2:
        risk_notes.append("Recent repayment delays are elevated.")
    if bill_amt_1 > limit_bal * 0.75 or bill_amt_2 > limit_bal * 0.75:
        risk_notes.append("Recent bills are a large share of the credit limit.")
    if payment_1 < 1000 or payment_2 < 1000:
        risk_notes.append("Recent payments are relatively low compared with the outstanding balance.")
    if not risk_notes:
        risk_notes.append("Current pattern looks stable and lower risk.")

    for note in risk_notes:
        st.info(note)

    st.markdown("### Customer Summary")
    summary_df = pd.DataFrame([
        {"Field": "Credit Limit", "Value": f"{limit_bal:,.0f}"},
        {"Field": "Age", "Value": age},
        {"Field": "Repayment Status (PAY_1)", "Value": pay_1},
        {"Field": "Bill Amount 1", "Value": f"{bill_amt_1:,.0f}"},
        {"Field": "Payment Amount 1", "Value": f"{payment_1:,.0f}"},
        {"Field": "Risk Probability", "Value": f"{probability:.2%}"},
    ])
    st.dataframe(summary_df, use_container_width=True)

else:
    st.markdown("### Welcome")
    st.write("Use the panel on the left to enter a customer profile and get an instant default-risk estimate.")
    st.info("This app uses behavioral credit features such as repayment history, recent bill activity, and payment behavior for prediction.")
