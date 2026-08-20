import os
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "credit_card_default_model.joblib"
METRICS_PATH = BASE_DIR / "final_metrics.csv"
IMPORTANCE_PATH = BASE_DIR / "feature_importance.csv"
PROFILE_PATH = BASE_DIR / "profile.jpg"


st.set_page_config(page_title="AI-Powered Credit Risk Prediction", page_icon="🏦", layout="wide")


CSS = """
<style>
    .main {
        background: linear-gradient(135deg, #f3f7ff 0%, #edf5f0 100%);
    }
    .stApp {
        background: linear-gradient(135deg, #f7faff 0%, #eef6ff 100%);
    }
    .hero-title {
        font-size: 2.6rem;
        font-weight: 800;
        color: #10253f;
        line-height: 1.15;
        margin-bottom: 0.4rem;
    }
    .hero-subtitle {
        font-size: 1.08rem;
        color: #415a7a;
        margin-bottom: 1rem;
    }
    .section-title {
        font-size: 1.6rem;
        font-weight: 700;
        color: #10253f;
        margin-top: 1rem;
        margin-bottom: 0.6rem;
    }
    .glass-card {
        background: rgba(255,255,255,0.82);
        border: 1px solid rgba(18,56,97,0.08);
        border-radius: 18px;
        padding: 1.2rem;
        box-shadow: 0 12px 30px rgba(18,56,97,0.08);
    }
    .tech-card {
        background: linear-gradient(135deg, #ffffff 0%, #f5f9ff 100%);
        border-radius: 16px;
        padding: 1rem;
        border: 1px solid rgba(18,56,97,0.06);
        box-shadow: 0 8px 18px rgba(18,56,97,0.04);
        height: 100%;
    }
    .result-card {
        background: linear-gradient(135deg, #f4fbf7 0%, #eefaf4 100%);
        border-radius: 22px;
        padding: 1.5rem;
        border: 1px solid rgba(23, 128, 84, 0.12);
        box-shadow: 0 12px 28px rgba(8, 65, 42, 0.07);
    }
    .risk-high { background: linear-gradient(135deg, #ffe9e7 0%, #fff3f0 100%); border: 1px solid rgba(220,53,69,0.12); }
    .risk-medium { background: linear-gradient(135deg, #fff8e8 0%, #fff9f4 100%); border: 1px solid rgba(255,170,0,0.15); }
    .risk-low { background: linear-gradient(135deg, #eafaf1 0%, #f0fff5 100%); border: 1px solid rgba(40,167,69,0.12); }
    .nav-link {
        color: #1a2d4d; font-weight: 600; text-decoration: none;
    }
</style>
"""

st.markdown(CSS, unsafe_allow_html=True)


@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

    bundle = joblib.load(MODEL_PATH)
    if isinstance(bundle, dict):
        return bundle.get("model"), bundle.get("feature_columns")
    return bundle, None


@st.cache_data
def load_metrics():
    if METRICS_PATH.exists():
        return pd.read_csv(METRICS_PATH)

    model, feature_columns = load_model()
    try:
        from credit_card_default_pipeline import build_feature_engineering, load_dataset
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
        from sklearn.model_selection import train_test_split

        dataset = load_dataset(BASE_DIR / "default of credit card clients.csv")
        if "ID" in dataset.columns:
            dataset = dataset.drop(columns=["ID"])
        if "default.payment.next.month" not in dataset.columns and "dpnm" in dataset.columns:
            dataset = dataset.rename(columns={"dpnm": "default.payment.next.month"})
        dataset = build_feature_engineering(dataset)
        X = dataset.drop(columns=["default.payment.next.month"])
        y = dataset["default.payment.next.month"]
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
        X_test = X_test.reindex(columns=feature_columns, fill_value=0)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        metrics = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1 Score": f1_score(y_test, y_pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, y_prob),
        }
        pd.DataFrame([metrics]).to_csv(METRICS_PATH, index=False)
        return pd.DataFrame([metrics])
    except Exception:
        return pd.DataFrame([{"Accuracy": 0.0, "Precision": 0.0, "Recall": 0.0, "F1 Score": 0.0, "ROC-AUC": 0.0}])


@st.cache_data
def load_importance():
    if IMPORTANCE_PATH.exists():
        df = pd.read_csv(IMPORTANCE_PATH)
        return df.head(10).sort_values("Importance", ascending=False).reset_index(drop=True)

    model, feature_columns = load_model()
    try:
        from credit_card_default_pipeline import build_feature_engineering, load_dataset
        from sklearn.inspection import permutation_importance
        from sklearn.model_selection import train_test_split

        dataset = load_dataset(BASE_DIR / "default of credit card clients.csv")
        if "ID" in dataset.columns:
            dataset = dataset.drop(columns=["ID"])
        if "default.payment.next.month" not in dataset.columns and "dpnm" in dataset.columns:
            dataset = dataset.rename(columns={"dpnm": "default.payment.next.month"})
        dataset = build_feature_engineering(dataset)
        X = dataset.drop(columns=["default.payment.next.month"])
        y = dataset["default.payment.next.month"]
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
        X_test = X_test.reindex(columns=feature_columns, fill_value=0)
        perm = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=42, scoring="roc_auc", n_jobs=-1)
        df = pd.DataFrame({"Feature": X_test.columns, "Importance": perm.importances_mean}).sort_values("Importance", ascending=False).reset_index(drop=True)
        df.head(10).to_csv(IMPORTANCE_PATH, index=False)
        return df.head(10)
    except Exception:
        return pd.DataFrame([{"Feature": "LIMIT_BAL", "Importance": 0.0}])


@st.cache_resource
def load_profile_image():
    if PROFILE_PATH.exists():
        return PROFILE_PATH
    return None


def get_risk_level(probability: float) -> tuple[str, str, str]:
    if probability < 0.30:
        return "LOW", "#2e7d32", "risk-low"
    if probability < 0.60:
        return "MEDIUM", "#f0ad4e", "risk-medium"
    return "HIGH", "#d32f2f", "risk-high"


def make_customer_df(inputs: dict, feature_columns: list[str]):
    df = pd.DataFrame([inputs])
    expected = [
        "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE", "PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
        "BILL_AMT1", "BILL_AMT2", "BILL_AMT3", "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
        "PAY_AMT1", "PAY_AMT2", "PAY_AMT3", "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
    ]

    for col in expected:
        if col not in df.columns:
            df[col] = 0

    if "PAY_0" in df.columns and "PAY_1" not in df.columns:
        df = df.rename(columns={"PAY_0": "PAY_1"})

    df = df[expected]

    # Add engineered features exactly as the model expects.
    # The saved pipeline was trained with these engineered columns created during the original training process.
    bill_cols = [f"BILL_AMT{i}" for i in range(1, 7)]
    payment_cols = [f"PAY_AMT{i}" for i in range(1, 7)]
    pay_status_cols = ["PAY_1", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]

    df["avg_bill_amount"] = df[bill_cols].mean(axis=1)
    df["max_bill_amount"] = df[bill_cols].max(axis=1)
    df["avg_payment_amount"] = df[payment_cols].mean(axis=1)
    df["max_payment_amount"] = df[payment_cols].max(axis=1)
    df["avg_payment_delay"] = df[pay_status_cols].mean(axis=1)
    df["max_payment_delay"] = df[pay_status_cols].max(axis=1)
    df["delayed_months"] = (df[pay_status_cols] > 0).sum(axis=1)
    df["severe_delay"] = (df[pay_status_cols] >= 2).sum(axis=1)
    df["credit_utilization"] = df["BILL_AMT1"] / (df["LIMIT_BAL"] + 1)
    df["avg_credit_utilization"] = df["avg_bill_amount"] / (df["LIMIT_BAL"] + 1)
    df["payment_bill_ratio"] = df["avg_payment_amount"] / (df["avg_bill_amount"].abs() + 1)
    df["bill_trend"] = df["BILL_AMT1"] - df["BILL_AMT6"]
    df["bill_growth_ratio"] = df["BILL_AMT1"] / (df["BILL_AMT6"].abs() + 1)
    df["payment_trend"] = df["PAY_AMT1"] - df["PAY_AMT6"]
    df["low_payment_months"] = (df[payment_cols] <= 0).sum(axis=1)

    if feature_columns is not None:
        missing = [col for col in feature_columns if col not in df.columns]
        if missing:
            raise ValueError(f"Missing required model feature columns: {missing}")
        df = df[feature_columns]

    return df


@st.cache_resource
def get_sidebar_nav():
    return {
        "Project Overview": "overview",
        "Credit Risk Prediction": "prediction",
    }


def render_overview():
    profile_file = load_profile_image()

    st.markdown('<div class="hero-title">AI-Powered Credit Card Default Risk Prediction</div>', unsafe_allow_html=True)
    st.markdown('<div class="hero-subtitle">Machine Learning Based Credit Risk Assessment System</div>', unsafe_allow_html=True)
    st.markdown(
        "This system uses machine learning to analyze customer credit and repayment behavior and estimate the probability of credit card default.",
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([1.7, 1])
    with col1:
        st.markdown('<div class="section-title">PROJECT PURPOSE</div>', unsafe_allow_html=True)
        st.write(
            "The purpose of this project is to use machine learning to identify customers who may have a higher probability of default based on their credit information, repayment behavior, bill amounts, and previous payments."
        )

        st.markdown('<div class="section-title">PROBLEM STATEMENT</div>', unsafe_allow_html=True)
        st.write(
            "Financial institutions need efficient and data-driven methods to assess credit-default risk. Manual assessment can be time-consuming, inconsistent, and difficult to scale across large portfolios."
        )

        st.markdown('<div class="section-title">SOLUTION</div>', unsafe_allow_html=True)
        st.write(
            "The system analyzes customer credit and payment behavior and produces a default prediction, a default probability, and a risk level for faster credit decision support."
        )

        st.markdown('<div class="section-title">DATASET</div>', unsafe_allow_html=True)
        st.write(
            "UCI Default of Credit Card Clients Dataset — 30,000 customer records with credit, payment, and repayment behavior information."
        )

    with col2:
        if profile_file and os.path.exists(profile_file):
            st.image(str(profile_file), width=280)
        else:
            st.image("profile.jpg", width=280)
        st.markdown("<div style='text-align:center; margin-top:0.8rem;'><strong>Muhammad Safdar</strong><br>AI Graduate | AI/ML Engineer</div>", unsafe_allow_html=True)

    st.markdown('<div class="section-title">TECHNOLOGIES</div>', unsafe_allow_html=True)
    techs = ["Python", "Pandas", "NumPy", "Scikit-learn", "XGBoost", "Matplotlib", "Streamlit", "Joblib"]
    cols = st.columns(4)
    for idx, tech in enumerate(techs):
        with cols[idx % 4]:
            st.markdown(f"<div class='tech-card'><center><strong>{tech}</strong></center></div>", unsafe_allow_html=True)

    st.markdown('<div class="section-title">MACHINE LEARNING WORKFLOW</div>', unsafe_allow_html=True)
    workflow = [
        "Dataset",
        "Data Cleaning",
        "EDA",
        "Feature Engineering",
        "Model Training",
        "Cross Validation",
        "Hyperparameter Tuning",
        "Model Evaluation",
        "Real-Time Prediction",
    ]
    workflow_html = " ↓ ".join(workflow)
    st.markdown(f"<div class='glass-card'><strong>{workflow_html}</strong></div>", unsafe_allow_html=True)

    st.markdown('<div class="section-title">PROJECT OUTCOME</div>', unsafe_allow_html=True)
    st.write(
        "The trained model provides a probability-based estimate of whether a customer is likely to default on their credit card payment."
    )
    st.warning(
        "This application is an ML-based decision-support prototype and should not be used as the sole basis for financial or credit decisions."
    )


def render_prediction():
    model, feature_columns = load_model()
    metrics_df = load_metrics()
    importance_df = load_importance()

    st.markdown('<div class="section-title">Credit Risk Prediction</div>', unsafe_allow_html=True)

    left, right = st.columns([1, 1])

    with left:
        st.subheader("Customer Information")
        limit_bal = st.number_input("LIMIT_BAL", min_value=0, value=200000, step=1000)
        sex = st.selectbox("SEX", [1, 2], index=0)
        education = st.selectbox("EDUCATION", [1, 2, 3, 4], index=1)
        marriage = st.selectbox("MARRIAGE", [0, 1, 2, 3], index=1)
        age = st.number_input("AGE", min_value=18, max_value=100, value=35)

    with right:
        st.subheader("Repayment History")
        pay_1 = st.slider("PAY_1", -2, 8, 0)
        pay_2 = st.slider("PAY_2", -2, 8, 0)
        pay_3 = st.slider("PAY_3", -2, 8, 0)
        pay_4 = st.slider("PAY_4", -2, 8, 0)
        pay_5 = st.slider("PAY_5", -2, 8, 0)
        pay_6 = st.slider("PAY_6", -2, 8, 0)

    st.subheader("Billing Amounts")
    bill_cols = st.columns(3)
    bill_values = {
        "BILL_AMT1": bill_cols[0].number_input("BILL_AMT1", value=30000, step=1000),
        "BILL_AMT2": bill_cols[1].number_input("BILL_AMT2", value=25000, step=1000),
        "BILL_AMT3": bill_cols[2].number_input("BILL_AMT3", value=23000, step=1000),
    }
    bill_cols2 = st.columns(3)
    bill_values.update({
        "BILL_AMT4": bill_cols2[0].number_input("BILL_AMT4", value=22000, step=1000),
        "BILL_AMT5": bill_cols2[1].number_input("BILL_AMT5", value=21000, step=1000),
        "BILL_AMT6": bill_cols2[2].number_input("BILL_AMT6", value=20000, step=1000),
    })

    st.subheader("Previous Payments")
    pay_amt_cols = st.columns(3)
    pay_values = {
        "PAY_AMT1": pay_amt_cols[0].number_input("PAY_AMT1", value=2000, step=100),
        "PAY_AMT2": pay_amt_cols[1].number_input("PAY_AMT2", value=2000, step=100),
        "PAY_AMT3": pay_amt_cols[2].number_input("PAY_AMT3", value=2500, step=100),
    }
    pay_amt_cols2 = st.columns(3)
    pay_values.update({
        "PAY_AMT4": pay_amt_cols2[0].number_input("PAY_AMT4", value=2200, step=100),
        "PAY_AMT5": pay_amt_cols2[1].number_input("PAY_AMT5", value=2000, step=100),
        "PAY_AMT6": pay_amt_cols2[2].number_input("PAY_AMT6", value=2500, step=100),
    })

    input_col, action_col, reset_col = st.columns([2, 1, 1])
    with action_col:
        predict_clicked = st.button("🔍 Predict Credit Risk", use_container_width=True)
    with reset_col:
        if st.button("Reset", use_container_width=True):
            st.rerun()

    if predict_clicked:
        try:
            feature_input = {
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
                **bill_values,
                **pay_values,
            }

            if feature_columns is not None:
                prepared = make_customer_df(feature_input, feature_columns)
            else:
                prepared = make_customer_df(feature_input, None)

            prediction = model.predict(prepared)[0]
            probabilities = model.predict_proba(prepared)[0]
            default_prob = float(probabilities[1])
            no_default_prob = float(probabilities[0])
            risk_level, risk_color, risk_class = get_risk_level(default_prob)

            st.markdown(f"<div class='result-card {risk_class}'><h3>{'🔴 DEFAULT RISK DETECTED' if prediction == 1 else '🟢 NO DEFAULT PREDICTED'}</h3></div>", unsafe_allow_html=True)

            st.write("")
            colA, colB, colC = st.columns(3)
            with colA:
                st.metric("Default Probability", f"{default_prob:.2%}")
            with colB:
                st.metric("No-Default Probability", f"{no_default_prob:.2%}")
            with colC:
                st.metric("Risk Level", risk_level)

            st.progress(default_prob)

            if prediction == 1:
                st.info(f"Based on the submitted credit and repayment information, the model estimates a {default_prob:.2%} probability of default.")
            else:
                st.success(f"Based on the submitted credit and repayment information, the model estimates a {default_prob:.2%} probability of default. This is a lower-risk profile based on the current inputs.")

            interpretation = (
                "Based on the submitted credit and repayment information, the model estimates a "
                f"{default_prob:.2%} probability of default."
            )
            st.caption(interpretation)

            st.write("")
            st.markdown('<div class="section-title">MODEL PERFORMANCE</div>', unsafe_allow_html=True)
            perf = metrics_df.iloc[0].to_dict()
            perf_cols = st.columns(5)
            metric_items = [
                ("Accuracy", perf.get("Accuracy", 0.0)),
                ("Precision", perf.get("Precision", 0.0)),
                ("Recall", perf.get("Recall", 0.0)),
                ("F1 Score", perf.get("F1 Score", 0.0)),
                ("ROC-AUC", perf.get("ROC-AUC", 0.0)),
            ]
            for i, (label, value) in enumerate(metric_items):
                with perf_cols[i]:
                    st.markdown(f"<div class='glass-card'><center><small>{label}</small><br><strong>{value:.4f}</strong></center></div>", unsafe_allow_html=True)

            st.write("")
            st.markdown('<div class="section-title">TOP 10 FEATURE IMPORTANCE</div>', unsafe_allow_html=True)
            fig, ax = plt.subplots(figsize=(10, 5))
            top = importance_df.head(10).sort_values("Importance")
            ax.barh(top["Feature"], top["Importance"], color="#0b6efd")
            ax.set_title("Top 10 Features")
            ax.set_xlabel("Importance")
            ax.invert_yaxis()
            plt.tight_layout()
            st.pyplot(fig)

        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.info("Please verify the input values and model feature order before submitting again.")


def main():
    pages = ["Project Overview", "Credit Risk Prediction"]
    page = st.sidebar.radio("PROJECT", pages, index=0)

    if page == "Project Overview":
        render_overview()
    else:
        render_prediction()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        st.error(f"Application error: {exc}")
        st.stop()
