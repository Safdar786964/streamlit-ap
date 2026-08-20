import os
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")


DATASET_PATH = Path(__file__).resolve().parent / "default of credit card clients.csv"
PROJECT_PATH = Path(__file__).resolve().parent
TARGET_NAME = "default.payment.next.month"


def load_dataset(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")

    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    # UCI Credit Card dataset often uses 'dpnm' as target in some downloads.
    if TARGET_NAME not in df.columns and "dpnm" in df.columns:
        df = df.rename(columns={"dpnm": TARGET_NAME})

    # Some versions use PAY_1 instead of PAY_0; normalize to PAY_1..PAY_6 style.
    if "PAY_1" in df.columns and "PAY_0" not in df.columns:
        pass

    return df


def inspect_dataset(df: pd.DataFrame):
    print("Dataset shape:", df.shape)
    print("Columns:", df.columns.tolist())
    print("\nInfo:")
    df.info()
    print("\nTarget distribution:\n", df[TARGET_NAME].value_counts())
    print("\nTarget percentage:\n", (df[TARGET_NAME].value_counts(normalize=True) * 100).round(2))


def build_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    bill_cols = [col for col in df.columns if col.startswith("BILL_AMT")]
    payment_cols = [col for col in df.columns if col.startswith("PAY_AMT")]

    pay_status_cols = [
        col for col in df.columns
        if col.startswith("PAY_") and not col.startswith("PAY_AMT") and col.split("_")[-1].isdigit()
    ]
    pay_status_cols = sorted(pay_status_cols, key=lambda x: int(x.split("_")[-1]))

    if not bill_cols:
        raise ValueError("No bill amount columns found. Check the dataset schema.")
    if not payment_cols:
        raise ValueError("No payment amount columns found. Check the dataset schema.")
    if not pay_status_cols:
        raise ValueError("No payment status columns found. Check the dataset schema.")

    df = df.copy()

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

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df


def prepare_model_data(df: pd.DataFrame):
    df = df.copy()
    df = df.drop_duplicates().reset_index(drop=True)

    if "ID" in df.columns:
        df = df.drop(columns=["ID"])

    if TARGET_NAME not in df.columns:
        possible_targets = [col for col in df.columns if "default" in col.lower() or "dpnm" in col.lower()]
        if not possible_targets:
            raise ValueError(f"Target column {TARGET_NAME} not found in dataset columns: {df.columns.tolist()}")
        df = df.rename(columns={possible_targets[0]: TARGET_NAME})

    df = build_feature_engineering(df)

    X = df.drop(columns=[TARGET_NAME])
    y = df[TARGET_NAME]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    preprocessor = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    logistic_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)),
    ])

    rf_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(n_estimators=400, class_weight="balanced", random_state=42, n_jobs=-1)),
    ])

    xgb_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", XGBClassifier(
            n_estimators=400,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        )),
    ])

    hist_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, random_state=42)),
    ])

    models = {
        "Logistic Regression": logistic_pipeline,
        "Random Forest": rf_pipeline,
        "XGBoost": xgb_pipeline,
        "HistGradientBoosting": hist_pipeline,
    }

    return X_train, X_test, y_train, y_test, models


def train_and_compare_models(X_train, X_test, y_train, y_test, models):
    results = []

    for name, model in models.items():
        print(f"\nTraining {name}...")
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        metrics = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1 Score": f1_score(y_test, y_pred, zero_division=0),
            "ROC-AUC": roc_auc_score(y_test, y_prob),
        }
        results.append(metrics)

    results_df = pd.DataFrame(results).sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
    print("\nModel comparison:")
    print(results_df.to_string(index=False))
    return results_df


def cross_validate_models(X_train, y_train, models):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {"accuracy": "accuracy", "precision": "precision", "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"}

    cv_results = []
    for name, model in models.items():
        print(f"Cross-validating {name}...")
        scores = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
        cv_results.append({
            "Model": name,
            "CV Accuracy": scores["test_accuracy"].mean(),
            "CV Precision": scores["test_precision"].mean(),
            "CV Recall": scores["test_recall"].mean(),
            "CV F1": scores["test_f1"].mean(),
            "CV ROC-AUC": scores["test_roc_auc"].mean(),
        })

    cv_df = pd.DataFrame(cv_results).sort_values("CV ROC-AUC", ascending=False).reset_index(drop=True)
    print("\nCross-validation summary:")
    print(cv_df.to_string(index=False))
    return cv_df


def tune_top_models(X_train, y_train, cv):
    preprocessor = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    rf_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(class_weight="balanced", random_state=42, n_jobs=-1)),
    ])

    xgb_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", XGBClassifier(random_state=42, n_jobs=-1)),
    ])

    models_to_tune = {}

    rf_params = {
        "model__n_estimators": [300, 500, 700],
        "model__max_depth": [5, 8, 12, 16, None],
        "model__min_samples_split": [2, 5, 10],
        "model__min_samples_leaf": [1, 2, 4],
        "model__max_features": ["sqrt", "log2"],
    }

    rf_search = RandomizedSearchCV(
        rf_pipeline,
        rf_params,
        n_iter=10,
        scoring="roc_auc",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        verbose=0,
    )
    rf_search.fit(X_train, y_train)
    models_to_tune["Random Forest"] = rf_search.best_estimator_
    print("Best RF parameters:", rf_search.best_params_)
    print("Best RF ROC-AUC:", rf_search.best_score_)

    xgb_params = {
        "model__n_estimators": [200, 300, 500, 700],
        "model__max_depth": [2, 3, 4, 5, 6],
        "model__learning_rate": [0.01, 0.03, 0.05, 0.1],
        "model__subsample": [0.7, 0.8, 0.9, 1.0],
        "model__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
        "model__min_child_weight": [1, 3, 5],
    }

    xgb_search = RandomizedSearchCV(
        xgb_pipeline,
        xgb_params,
        n_iter=10,
        scoring="roc_auc",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        verbose=0,
    )
    xgb_search.fit(X_train, y_train)
    models_to_tune["XGBoost"] = xgb_search.best_estimator_
    print("Best XGB parameters:", xgb_search.best_params_)
    print("Best XGB ROC-AUC:", xgb_search.best_score_)

    return models_to_tune


def evaluate_final_model(model, X_test, y_test):
    final_pred = model.predict(X_test)
    final_prob = model.predict_proba(X_test)[:, 1]

    final_accuracy = accuracy_score(y_test, final_pred)
    final_precision = precision_score(y_test, final_pred, zero_division=0)
    final_recall = recall_score(y_test, final_pred, zero_division=0)
    final_f1 = f1_score(y_test, final_pred, zero_division=0)
    final_auc = roc_auc_score(y_test, final_prob)

    print("\n================================")
    print("FINAL MODEL PERFORMANCE")
    print("================================")
    print(f"Accuracy : {final_accuracy:.4f}")
    print(f"Precision: {final_precision:.4f}")
    print(f"Recall   : {final_recall:.4f}")
    print(f"F1 Score : {final_f1:.4f}")
    print(f"ROC-AUC  : {final_auc:.4f}")

    print("\nClassification report:\n")
    print(classification_report(y_test, final_pred, target_names=["No Default", "Default"]))

    cm = confusion_matrix(y_test, final_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["No Default", "Default"], yticklabels=["No Default", "Default"])
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

    return {
        "Accuracy": final_accuracy,
        "Precision": final_precision,
        "Recall": final_recall,
        "F1 Score": final_f1,
        "ROC-AUC": final_auc,
    }


def show_feature_importance(model, X_test, y_test):
    perm = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=42, scoring="roc_auc", n_jobs=-1)
    importance_df = pd.DataFrame({"Feature": X_test.columns, "Importance": perm.importances_mean})
    importance_df = importance_df.sort_values("Importance", ascending=False).reset_index(drop=True)

    print("\nTop 15 features by importance:")
    print(importance_df.head(15).to_string(index=False))

    top_features = importance_df.head(15).sort_values("Importance")
    plt.figure(figsize=(10, 7))
    plt.barh(top_features["Feature"], top_features["Importance"])
    plt.xlabel("Permutation Importance")
    plt.ylabel("Feature")
    plt.title("Top Credit Default Risk Features")
    plt.tight_layout()
    plt.show()

    return importance_df


def stress_test_model(model, X_test):
    sample = X_test.iloc[[0]].copy()
    sample["PAY_1"] = 6
    sample["PAY_2"] = 5
    sample["PAY_3"] = 4
    sample["BILL_AMT1"] = sample["LIMIT_BAL"] * 0.90
    sample["BILL_AMT2"] = sample["LIMIT_BAL"] * 0.85
    sample["PAY_AMT1"] = 0
    sample["PAY_AMT2"] = 0

    # Rebuild engineered features for the stressed row
    bill_cols = [col for col in sample.columns if col.startswith("BILL_AMT")]
    payment_cols = [col for col in sample.columns if col.startswith("PAY_AMT")]
    pay_status_cols = [col for col in sample.columns if col.startswith("PAY_") and col != TARGET_NAME]
    sample["avg_bill_amount"] = sample[bill_cols].mean(axis=1)
    sample["max_bill_amount"] = sample[bill_cols].max(axis=1)
    sample["avg_payment_amount"] = sample[payment_cols].mean(axis=1)
    sample["max_payment_amount"] = sample[payment_cols].max(axis=1)
    sample["avg_payment_delay"] = sample[pay_status_cols].mean(axis=1)
    sample["max_payment_delay"] = sample[pay_status_cols].max(axis=1)
    sample["delayed_months"] = (sample[pay_status_cols] > 0).sum(axis=1)
    sample["severe_delay"] = (sample[pay_status_cols] >= 2).sum(axis=1)
    sample["credit_utilization"] = sample["BILL_AMT1"] / (sample["LIMIT_BAL"] + 1)
    sample["avg_credit_utilization"] = sample["avg_bill_amount"] / (sample["LIMIT_BAL"] + 1)
    sample["payment_bill_ratio"] = sample["avg_payment_amount"] / (sample["avg_bill_amount"].abs() + 1)
    sample["bill_trend"] = sample["BILL_AMT1"] - sample["BILL_AMT6"]
    sample["bill_growth_ratio"] = sample["BILL_AMT1"] / (sample["BILL_AMT6"].abs() + 1)
    sample["payment_trend"] = sample["PAY_AMT1"] - sample["PAY_AMT6"]
    sample["low_payment_months"] = (sample[payment_cols] <= 0).sum(axis=1)

    prediction = model.predict(sample)[0]
    probability = model.predict_proba(sample)[0][1]
    print("\nStress test sample prediction:", prediction)
    print("Stress test default probability:", f"{probability:.2%}")


def save_outputs(model, metrics, importance_df):
    os.makedirs(PROJECT_PATH, exist_ok=True)
    model_path = PROJECT_PATH / "credit_card_default_model.joblib"
    metrics_path = PROJECT_PATH / "final_metrics.csv"
    importance_path = PROJECT_PATH / "feature_importance.csv"

    joblib.dump(model, model_path)
    pd.DataFrame([metrics]).to_csv(metrics_path, index=False)
    importance_df.to_csv(importance_path, index=False)

    print(f"\nModel saved to: {model_path}")
    print(f"Metrics saved to: {metrics_path}")
    print(f"Feature importance saved to: {importance_path}")


def main():
    print("Loading dataset...")
    df = load_dataset(DATASET_PATH)
    inspect_dataset(df)

    print("\nPreparing train/test split and models...")
    X_train, X_test, y_train, y_test, models = prepare_model_data(df)

    train_and_compare_models(X_train, X_test, y_train, y_test, models)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_df = cross_validate_models(X_train, y_train, models)

    top_models = cv_df.sort_values("CV ROC-AUC", ascending=False)["Model"].head(2).tolist()
    print("\nTop 2 models from CV:", top_models)

    tuned_candidates = tune_top_models(X_train, y_train, cv)

    if "Random Forest" in tuned_candidates and "XGBoost" in tuned_candidates:
        rf_prob = tuned_candidates["Random Forest"].predict_proba(X_test)[:, 1]
        xgb_prob = tuned_candidates["XGBoost"].predict_proba(X_test)[:, 1]
        rf_score = roc_auc_score(y_test, rf_prob)
        xgb_score = roc_auc_score(y_test, xgb_prob)
        final_model = tuned_candidates["Random Forest"] if rf_score >= xgb_score else tuned_candidates["XGBoost"]
        final_model_name = "Tuned Random Forest" if rf_score >= xgb_score else "Tuned XGBoost"
    else:
        final_model = next(iter(tuned_candidates.values())) if tuned_candidates else list(models.values())[0]
        final_model_name = "Best Tuned Model"

    print(f"\nFINAL MODEL: {final_model_name}")
    metrics = evaluate_final_model(final_model, X_test, y_test)
    importance_df = show_feature_importance(final_model, X_test, y_test)
    save_outputs(final_model, metrics, importance_df)
    stress_test_model(final_model, X_test)


if __name__ == "__main__":
    main()
