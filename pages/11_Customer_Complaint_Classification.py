from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Complaint Classification", layout="wide")
st.title("Customer Complaint Classification")
st.caption("NLP | TF-IDF | Logistic Regression")
st.write("Enter an English-language financial complaint to predict its product category.")

a, b, c = st.columns(3)
a.metric("Accuracy", "83.21%")
b.metric("Macro F1", "70.85%")
c.metric("Categories", "11")
st.caption("Notebook results on the 20% holdout also used for model selection.")

model_path = Path(__file__).resolve().parents[1] / "models" / "customer_complaint_model.pkl"

@st.cache_resource
def load_model(path, modified_time):
    return joblib.load(path)

if not model_path.is_file():
    st.warning("Model file missing. Copy customer_complaint_model.pkl into the models folder.")
    st.stop()

try:
    model = load_model(model_path, model_path.stat().st_mtime_ns)
except Exception as error:
    st.error(f"Model could not be loaded: {error}")
    st.info("Check that the scikit-learn version matches your training environment.")
    st.stop()

examples = {
    "Custom complaint": "",
    "Credit card": "My credit card was charged twice for the same purchase.",
    "Mortgage": "I am having problems with my monthly mortgage payments.",
    "Debt collection": "A collection agency keeps calling me about a debt I already paid.",
    "Credit reporting": "There is incorrect information on my credit report."
}

st.subheader("Complaint classifier")
example = st.selectbox("Choose an example or enter your own complaint", list(examples))
complaint = st.text_area(
    "Complaint text",
    value=examples[example],
    height=150,
    key=f"complaint_{example}"
)
st.caption("Use English text. Do not enter account numbers or other personal information.")

if st.button("Classify complaint", type="primary"):
    if not complaint.strip():
        st.warning("Please enter a complaint.")
    else:
        try:
            prediction = model.predict([complaint.strip()])[0]
            probabilities = model.predict_proba([complaint.strip()])[0]
            scores = pd.DataFrame({
                "Category": model.classes_,
                "Probability (%)": probabilities * 100
            }).sort_values("Probability (%)", ascending=False).reset_index(drop=True)
            st.success(f"Predicted category: {prediction}")
            st.metric("Model probability", f"{scores.loc[0, 'Probability (%)']:.1f}%")
            st.subheader("Category probabilities")
            st.bar_chart(scores.set_index("Category")["Probability (%)"])
            st.dataframe(scores.round(2), hide_index=True)
        except Exception as error:
            st.error(f"Classification failed: {error}")

st.info("This historical English-language model is an educational routing aid. Probabilities are model estimates, not guaranteed accuracy. Rare categories can be unreliable; human review is recommended.")
st.caption("Reference: https://amanxai.com/2022/11/28/consumer-complaint-classification-with-machine-learning/")
