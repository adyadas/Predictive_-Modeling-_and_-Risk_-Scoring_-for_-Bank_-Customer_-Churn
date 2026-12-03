from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from feature_engineering import add_features

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "best_model.pkl"
OUT = ROOT / "outputs"

st.set_page_config(page_title="Bank Customer Churn Intelligence", page_icon="🏦", layout="wide")
st.title("🏦 Bank Customer Churn — Predictive Risk Dashboard")
st.caption("Educational decision-support prototype. Predictions are estimates, not decisions about customers.")

if not MODEL_PATH.exists():
    st.error("Model not found. First run: python train_model.py")
    st.stop()

bundle = joblib.load(MODEL_PATH)
model = bundle["pipeline"]
default_threshold = float(bundle["threshold"])

with st.sidebar:
    st.header("Risk settings")
    threshold = st.slider("Churn decision threshold", 0.05, 0.90, default_threshold, 0.01)
    st.caption("Lower threshold catches more possible churners but may create more false alarms.")

tabs = st.tabs(["Customer risk calculator", "Portfolio overview", "Model insights", "What-if simulator"])

with tabs[0]:
    st.subheader("Calculate an individual customer's churn risk")
    c1, c2, c3 = st.columns(3)
    with c1:
        credit = st.number_input("Credit score", 300, 900, 650)
        geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
        gender = st.selectbox("Gender", ["Female", "Male"])
        age = st.number_input("Age", 18, 100, 40)
    with c2:
        tenure = st.number_input("Tenure (years)", 0, 10, 5)
        balance = st.number_input("Account balance", 0.0, 1000000.0, 75000.0, step=1000.0)
        products = st.number_input("Number of products", 1, 4, 2)
        salary = st.number_input("Estimated annual salary", 0.0, 1000000.0, 100000.0, step=1000.0)
    with c3:
        card = st.selectbox("Has credit card?", [1, 0], format_func=lambda x: "Yes" if x else "No")
        active = st.selectbox("Active member?", [1, 0], format_func=lambda x: "Yes" if x else "No")
    customer = pd.DataFrame([{
        "CreditScore": credit, "Geography": geography, "Gender": gender,
        "Age": age, "Tenure": tenure, "Balance": balance,
        "NumOfProducts": products, "HasCrCard": card,
        "IsActiveMember": active, "EstimatedSalary": salary
    }])
    if st.button("Predict churn risk", type="primary"):
        probability = float(model.predict_proba(add_features(customer))[:, 1][0])
        predicted = probability >= threshold
        st.metric("Estimated churn probability", f"{probability:.1%}")
        st.progress(min(max(probability, 0.0), 1.0))
        st.write("**Risk classification:**", "Potential churn" if predicted else "Lower predicted risk")
        st.caption(f"Decision threshold: {threshold:.0%}. Validate any retention action with human review.")

with tabs[1]:
    st.subheader("Portfolio overview")
    pred_file = OUT / "test_predictions.csv"
    if pred_file.exists():
        predictions = pd.read_csv(pred_file)
        m1, m2, m3 = st.columns(3)
        m1.metric("Test customers", f"{len(predictions):,}")
        m2.metric("Actual churn rate", f"{predictions.actual_churn.mean():.1%}")
        m3.metric("Average predicted risk", f"{predictions.churn_probability.mean():.1%}")
        fig = px.histogram(predictions, x="churn_probability", nbins=25,
                           title="Predicted churn probability distribution")
        st.plotly_chart(fig, use_container_width=True)
        fig2 = px.histogram(predictions, x="churn_probability", color="actual_churn",
                            nbins=25, barmode="overlay",
                            labels={"actual_churn": "Actual churn (0=No, 1=Yes)"},
                            title="Risk score distribution by actual outcome")
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Run train_model.py to generate portfolio prediction outputs.")

with tabs[2]:
    st.subheader("Model performance and feature importance")
    metrics_file = OUT / "selected_model_metrics.json"
    imp_file = OUT / "feature_importance.csv"
    if metrics_file.exists():
        metrics = json.loads(metrics_file.read_text())
        cols = st.columns(5)
        for col, label, key in zip(cols, ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
                                   ["accuracy", "precision", "recall", "f1", "roc_auc"]):
            col.metric(label, f"{metrics[key]:.3f}")
        st.write(f"Selected model: **{metrics['model']}** | threshold: **{metrics['threshold']:.2f}**")
        st.write("Confusion matrix (rows = actual, columns = predicted):")
        st.write(pd.DataFrame(metrics["confusion_matrix"],
                              index=["Actual retained", "Actual churned"],
                              columns=["Predicted retained", "Predicted churned"]))
    if imp_file.exists():
        importance = pd.read_csv(imp_file).sort_values("Importance", ascending=True)
        fig = px.bar(importance.tail(12), x="Importance", y="Feature", orientation="h",
                     title="Permutation feature importance (ROC-AUC decrease)")
        st.plotly_chart(fig, use_container_width=True)
    st.caption("Permutation importance describes predictive usefulness in this test split; it does not prove causation.")

with tabs[3]:
    st.subheader("What-if scenario simulator")
    st.write("Change engagement and product values to see how the model's estimate changes for a hypothetical customer.")
    base_customer = pd.DataFrame([{
        "CreditScore": 650, "Geography": "France", "Gender": "Female",
        "Age": 40, "Tenure": 5, "Balance": 75000.0,
        "NumOfProducts": 1, "HasCrCard": 1,
        "IsActiveMember": 0, "EstimatedSalary": 100000.0
    }])
    active_w = st.selectbox("Scenario: active member", [0, 1], index=0, key="active_whatif")
    products_w = st.slider("Scenario: number of products", 1, 4, 1, key="products_whatif")
    scenario = base_customer.copy()
    scenario.loc[0, "IsActiveMember"] = active_w
    scenario.loc[0, "NumOfProducts"] = products_w
    p_base = float(model.predict_proba(add_features(base_customer))[:, 1][0])
    p_scenario = float(model.predict_proba(add_features(scenario))[:, 1][0])
    a, b, c = st.columns(3)
    a.metric("Baseline probability", f"{p_base:.1%}")
    b.metric("Scenario probability", f"{p_scenario:.1%}")
    c.metric("Change", f"{(p_scenario-p_base):+.1%}")
    st.caption("This is a model-based scenario, not evidence that changing a product or activity status will cause churn risk to change.")

st.divider()
st.caption("Model trained on the supplied European_Bank.csv dataset. Use privacy, fairness, security, and human-review controls before any real-world banking use.")
