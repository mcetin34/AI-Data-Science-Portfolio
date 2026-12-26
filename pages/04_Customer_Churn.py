from pathlib import Path
import joblib
import pandas as pd
import sklearn
import streamlit as st

st.set_page_config(page_title='Customer Churn Prediction', layout='wide')
st.title('Customer Churn Prediction')
st.caption('Classification | Logistic Regression | Customer Retention')
st.write('Explore customer churn predictions using subscription, service and billing information.')
a, b, c, d = st.columns(4)
a.metric('Accuracy', '72.57%')
b.metric('Recall', '79.68%')
c.metric('F1-Score', '60.69%')
d.metric('ROC-AUC', '0.8351')
st.caption('Notebook holdout results; the same holdout was used for model selection.')

model_path = Path(__file__).resolve().parents[1] / 'models' / 'customer_churn_model.pkl'

@st.cache_resource
def load_model(path):
    return joblib.load(path)

if not model_path.is_file():
    st.warning('Add customer_churn_model.pkl to the models folder.')
    st.stop()
if sklearn.__version__ != '1.6.1':
    st.error(f'Expected scikit-learn 1.6.1; installed: {sklearn.__version__}.')
    st.stop()
try:
    model = load_model(model_path)
except Exception as error:
    st.error(f'Model could not be loaded: {error}')
    st.stop()

st.subheader('Customer profile simulator')
a, b, c = st.columns(3)
with a:
    st.markdown('**Customer profile**')
    gender = st.selectbox('Gender', ['Female', 'Male'])
    senior = st.selectbox('Senior citizen', [0, 1], format_func=lambda v: 'Yes' if v else 'No')
    partner = st.selectbox('Partner', ['No', 'Yes'])
    dependents = st.selectbox('Dependents', ['No', 'Yes'])
    tenure = st.slider('Tenure (months)', 1, 72, 12)
    phone = st.selectbox('Phone service', ['Yes', 'No'])
    lines = st.selectbox('Multiple lines', ['No', 'Yes'] if phone == 'Yes' else ['No phone service'])
with b:
    st.markdown('**Internet and additional services**')
    internet = st.selectbox('Internet service', ['DSL', 'Fiber optic', 'No'])
    options = ['No', 'Yes'] if internet != 'No' else ['No internet service']
    security = st.selectbox('Online security', options)
    backup = st.selectbox('Online backup', options)
    protection = st.selectbox('Device protection', options)
    support = st.selectbox('Tech support', options)
    tv = st.selectbox('Streaming TV', options)
    movies = st.selectbox('Streaming movies', options)
with c:
    st.markdown('**Contract and billing**')
    contract = st.selectbox('Contract', ['Month-to-month', 'One year', 'Two year'])
    paperless = st.selectbox('Paperless billing', ['Yes', 'No'])
    payment = st.selectbox('Payment method', ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'])
    monthly = st.number_input('Monthly charges', min_value=18.25, max_value=118.75, value=70.0, step=0.25)
    total = st.number_input('Total charges to date', min_value=0.0, value=840.0, step=10.0)
    st.caption('Enter the actual accumulated charges; they need not equal monthly charges × tenure.')

sample = pd.DataFrame([{
    'gender': gender, 'SeniorCitizen': senior, 'Partner': partner,
    'Dependents': dependents, 'tenure': tenure, 'PhoneService': phone,
    'MultipleLines': lines, 'InternetService': internet, 'OnlineSecurity': security,
    'OnlineBackup': backup, 'DeviceProtection': protection, 'TechSupport': support,
    'StreamingTV': tv, 'StreamingMovies': movies, 'Contract': contract,
    'PaperlessBilling': paperless, 'PaymentMethod': payment,
    'MonthlyCharges': monthly, 'TotalCharges': total
}])
try:
    # The saved pipeline performs encoding and scaling itself.
    sample = sample[list(model.feature_names_in_)]
    prediction = int(model.predict(sample)[0])
    positive_index = list(model.classes_).index(1)
    score = float(model.predict_proba(sample)[0, positive_index])
    st.subheader('Prediction')
    a, b = st.columns(2)
    a.metric('Predicted class', 'Churn' if prediction == 1 else 'Retained')
    b.metric('Model churn score', f'{score:.1%}')
    st.caption('The class-balanced model score is not a calibrated real-world probability.')
    st.subheader('Contract scenario comparison')
    scenarios = pd.concat([sample.assign(Contract=v) for v in ['Month-to-month', 'One year', 'Two year']], ignore_index=True)
    results = pd.DataFrame({'Contract': scenarios['Contract'], 'Churn score (%)': (model.predict_proba(scenarios)[:, positive_index]*100).round(2)})
    st.bar_chart(results, x='Contract', y='Churn score (%)')
    st.dataframe(results, hide_index=True)
except Exception as error:
    st.error(f'Prediction failed: {error}')
    st.stop()

st.info('Educational prototype. Contract scenarios are model estimates, not causal effects. Independent validation and probability calibration are needed before operational use.')
st.caption('Dataset: https://www.kaggle.com/datasets/blastchar/telco-customer-churn')
