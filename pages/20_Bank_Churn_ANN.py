import streamlit as st
import numpy as np
from pathlib import Path

st.title("Bank Customer Churn Prediction with ANN")
st.caption("Deep Learning | Educational demonstration")
root = Path(__file__).resolve().parents[1]
@st.cache_data
def load_weights():
    with np.load(root / "models" / "bank_churn_inference.npz", allow_pickle=False) as data:
        return {key: data[key] for key in data.files}

st.markdown("Original evaluation: 84.60% accuracy · 62.44% F1 · threshold 0.35")
with st.form("customer"):
    a,b = st.columns(2)
    with a:
        credit = st.number_input("Credit score", 350, 850, 650)
        age = st.number_input("Age", 18, 92, 40)
        tenure = st.slider("Tenure (years)", 0, 10, 5)
        balance = st.number_input("Balance", 0.0, 250898.09, 50000.0)
        products = st.slider("Number of products", 1, 4, 2)
    with b:
        card = st.selectbox("Credit card", [0,1], format_func=lambda v: "Yes" if v else "No")
        active = st.selectbox("Active member", [0,1], index=1, format_func=lambda v: "Yes" if v else "No")
        salary = st.number_input("Estimated salary", 0.0, 200000.0, 100000.0)
        country = st.selectbox("Geography", ["France","Germany","Spain"])
        gender = st.selectbox("Gender", ["Female","Male"])
    submitted = st.form_submit_button("Predict churn")
if submitted:
    d = load_weights()
    x = np.array([[credit,age,tenure,balance,products,card,active,salary,country=="Germany",country=="Spain",gender=="Male"]], dtype=float)
    x = ((x-d["mean"])/d["scale"]).astype(np.float32)
    for i in range(3):
        x = x @ d[f"w{i}"] + d[f"b{i}"]
        x = np.maximum(x,0) if i<2 else 1/(1+np.exp(-np.clip(x,-80,80)))
    score = float(x.item())
    st.metric("Churn score", f"{score:.2%}")
    st.write("Predicted churn" if score >= 0.35 else "Predicted retention")
    st.caption("Score is not a calibrated probability. Decision threshold: 0.35.")
st.info("Exploratory results; independent validation and fairness assessment are needed before operational use.")
