from pathlib import Path
import joblib
import pandas as pd
import sklearn
import streamlit as st

st.set_page_config(page_title='Predictive Maintenance', layout='wide')
st.title('Predictive Maintenance')
st.caption('Classification | Gradient Boosting | Industrial Machine Learning')
st.write('Explore machine failure predictions using industrial operating parameters.')
a, b, c, d = st.columns(4)
a.metric('Accuracy', '98.95%')
b.metric('Precision', '89.83%')
c.metric('Recall', '77.94%')
d.metric('F1-Score', '83.46%')
st.caption('Synthetic dataset; the same holdout was used for model selection. ROC-AUC: 0.9732.')

model_path = Path(__file__).resolve().parents[1] / 'models' / 'predictive_maintenance_model.pkl'

@st.cache_resource
def load_model(path, modified_time):
    return joblib.load(path)

if not model_path.is_file():
    st.warning('Add predictive_maintenance_model.pkl to the models folder.')
    st.stop()
if sklearn.__version__ != '1.6.1':
    st.error(f'Expected scikit-learn 1.6.1; installed: {sklearn.__version__}.')
    st.stop()
try:
    model = load_model(model_path, model_path.stat().st_mtime_ns)
except Exception as error:
    st.error(f'Model could not be loaded: {error}')
    st.stop()

st.subheader('Machine condition simulator')
a, b = st.columns(2)
with a:
    product_type = st.selectbox('Product quality type', ['L', 'M', 'H'], index=0)
    air = st.number_input('Air temperature (K)', 295.3, 304.5, 300.0, 0.1)
    process = st.number_input('Process temperature (K)', 305.7, 313.8, 310.0, 0.1)
with b:
    speed = st.number_input('Rotational speed (RPM)', 1168, 2886, 1503, 1)
    torque = st.number_input('Torque (Nm)', 3.8, 76.6, 40.1, 0.1)
    wear = st.slider('Tool wear (minutes)', 0, 253, 108)

difference = process - air
st.metric('Temperature difference (K)', f'{difference:.1f}')

sample = pd.DataFrame([{
    'Type': product_type,
    'Air temperature [K]': air,
    'Process temperature [K]': process,
    'Rotational speed [rpm]': speed,
    'Torque [Nm]': torque,
    'Tool wear [min]': wear,
    'Temperature_Difference': difference
}])
try:
    sample = sample[list(model.feature_names_in_)]
    prediction = int(model.predict(sample)[0])
    positive_index = list(model.classes_).index(1)
    score = float(model.predict_proba(sample)[0, positive_index])
    st.subheader('Prediction')
    a, b = st.columns(2)
    a.metric('Predicted class', 'Failure' if prediction == 1 else 'Normal')
    b.metric('Model failure score', f'{score:.2%}')
    st.caption('Model score, not a calibrated probability of a future failure.')
    st.subheader('Tool wear scenario comparison')
    wear_values = sorted(set([0, 50, 100, 150, 200, 253, wear]))
    scenarios = pd.concat([sample.assign(**{'Tool wear [min]': v}) for v in wear_values], ignore_index=True)
    results = pd.DataFrame({'Tool wear (min)': wear_values,
                            'Failure score (%)': (model.predict_proba(scenarios)[:, positive_index]*100).round(2)})
    st.line_chart(results, x='Tool wear (min)', y='Failure score (%)')
    st.dataframe(results, hide_index=True)
    st.caption('Other inputs are held fixed. Hypothetical combinations may not reflect real operating conditions.')
except Exception as error:
    st.error(f'Prediction failed: {error}')
    st.stop()

st.subheader('Holdout confusion matrix')
st.dataframe(pd.DataFrame([[1926, 6], [15, 53]], index=['Actual normal', 'Actual failure'], columns=['Predicted normal', 'Predicted failure']))
st.info('Educational prototype trained on synthetic data. It predicts current failure status, not remaining useful life or future failure time. Do not use for safety or maintenance decisions without independent real-world validation.')
st.caption('Dataset: https://archive.ics.uci.edu/dataset/601/ai4i')
