import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from shared.constants import *



@st.cache_data
def load_heart_data():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"
    columns = FEATURES + ["num"]

    df = pd.read_csv(url, names=columns)
    df = df.replace("?", np.nan).dropna()
    df["ca"] = df["ca"].astype(float)
    df["thal"] = df["thal"].astype(float)
    df["num"] = df["num"].apply(lambda x: 1 if x > 0 else 0)
    return df.astype(float)


@st.cache_resource
def train_heart_model():
    df = load_heart_data()
    X = df.drop(columns=["num"])
    y = df["num"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LogisticRegression(max_iter=1000, random_state=42, solver="liblinear")
    model.fit(X_train_scaled, y_train)

    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        #"F1 Score": f1_score(y_test, y_pred),
        "ROC AUC": auc(fpr, tpr),
    }

    results = X_test.copy()
    results["true_target"] = y_test
    results["prediction"] = y_pred

    fairness = []
    for sex_value, label in SEX.items():
        group = results[results["sex"] == sex_value]
        tn, fp, fn, tp = confusion_matrix(
            group["true_target"], group["prediction"], labels=[0, 1]
        ).ravel()
        false_negative_rate = fn / (fn + tp) if fn + tp > 0 else np.nan
        false_positive_rate = fp / (fp + tn) if fp + tn > 0 else np.nan
        fairness.append(
            {
                "Group": label,
                "False Negative Rate": false_negative_rate,
                "False Positive Rate": false_positive_rate,
                "Patients in Test Set": len(group),
            }
        )

    return {
        "df": df,
        "model": model,
        "scaler": scaler,
        "X_test": X_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "y_prob": y_prob,
        "roc": (fpr, tpr),
        "metrics": metrics,
        "fairness": pd.DataFrame(fairness),
    }
