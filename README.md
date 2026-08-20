# AI-Powered Credit Card Default Risk Prediction

## Project Overview

This project is a Streamlit-based credit-risk assessment application. It uses a trained machine-learning model to estimate the probability that a credit-card customer may default, based on credit information and repayment behavior.

## Problem Statement

Financial institutions need consistent, scalable methods for identifying customers who may have a higher risk of credit-card default. Manual assessment can be time-consuming and difficult to apply consistently across a large portfolio.

## Project Purpose

The application provides a probability-based estimate and risk level that can support credit-risk analysis. It is designed as an educational and decision-support prototype, not as an autonomous lending system.

## Dataset

The project uses the **UCI Default of Credit Card Clients Dataset**, containing 30,000 customer records with credit, repayment, billing, and payment information.

## Features

The model uses:

- Credit information such as credit limit, age, education, and marital status
- Monthly repayment status history
- Monthly bill amounts
- Previous payment amounts
- Engineered behavioral features, including utilization, payment ratios, trends, delay counts, and payment summaries

## Machine Learning Pipeline

Data Collection → Data Cleaning → EDA → Feature Engineering → Model Training → Cross Validation → Hyperparameter Tuning → Evaluation → Deployment

## Models

The training pipeline includes these models:

- Logistic Regression
- Random Forest
- XGBoost
- HistGradientBoosting

The deployed application loads the pre-trained model from `credit_card_default_model.joblib`. The model is not retrained when the app starts.

## Evaluation

The bundled evaluation artifact reports the following results for the saved model on the held-out test split:

| Metric | Score |
| --- | ---: |
| Accuracy | 0.8193 |
| Precision | 0.6662 |
| Recall | 0.3670 |
| F1 Score | 0.4733 |
| ROC-AUC | 0.7800 |

## Web Application

The Streamlit application provides:

- Project Overview
- Credit Risk Prediction
- Default Probability
- Risk Level
- Model Performance
- Feature Importance

## Technologies

Python, Pandas, NumPy, Scikit-learn, XGBoost, Streamlit, Matplotlib, Seaborn, and Joblib.

## Project Structure

```text
credit-card-default-prediction/
├── app.py
├── credit_card_default_model.joblib
├── final_metrics.csv
├── feature_importance.csv
├── profile.jpg
├── requirements.txt
├── credit_card_default_pipeline.py
├── default of credit card clients.csv
├── README.md
└── .gitignore
```

The local `.venv/` and Python cache directories are development-only and are excluded from Git.

## How to Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The application uses paths relative to `app.py`, so the saved model, metrics, feature-importance data, and profile image work locally and on Streamlit Community Cloud.

## Deployment

1. Push this project to a GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Connect your GitHub account and choose the repository.
4. Select the `main` branch and `app.py` as the main file.
5. Confirm `requirements.txt` is in the repository root.
6. Deploy and wait for the build to complete.
7. Open the generated public URL and test both pages and a prediction.

No secrets are required by the current application. If secrets are added later, store them in Streamlit Community Cloud Secrets rather than committing them to GitHub.

## Disclaimer

This application is an ML-based decision-support prototype and should not be used as the sole basis for financial or credit decisions.
