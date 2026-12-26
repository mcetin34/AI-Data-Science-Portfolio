from pathlib import Path
import joblib
import pandas as pd
import sklearn
import streamlit as st

st.set_page_config(page_title='Advertising Sales Prediction', layout='wide')
st.title('Advertising Sales Prediction')
st.caption('Regression | Gradient Boosting | Marketing Analytics')
st.write('Explore predicted sales under different advertising budget scenarios.')
a, b, c = st.columns(3)
a.metric('R²', '0.9594')
b.metric('RMSE', '1.1204')
c.metric('MAE', '0.8301')
st.caption('Notebook holdout results; the same holdout was used for model selection.')

model_path = Path(__file__).resolve().parents[1] / 'models' / 'advertising_sales_model.pkl'

@st.cache_resource
def load_model(path):
    return joblib.load(path)

if not model_path.is_file():
    st.warning('Add advertising_sales_model.pkl to the models folder.')
    st.stop()
if sklearn.__version__ != '1.6.1':
    st.error(f'Expected scikit-learn 1.6.1; installed: {sklearn.__version__}.')
    st.stop()
try:
    model = load_model(model_path)
except Exception as error:
    st.error(f'Model could not be loaded: {error}')
    st.stop()

st.subheader('Advertising budget simulator')
a, b, c = st.columns(3)
tv = a.slider('TV budget', 0.7, 296.4, 150.0, step=0.1)
radio = b.slider('Radio budget', 0.0, 49.6, 25.0, step=0.1)
newspaper = c.slider('Newspaper budget', 0.3, 114.0, 30.0, step=0.1)
st.caption('Inputs and predictions use the original dataset scale.')
sample = pd.DataFrame({'TV': [tv], 'Radio': [radio], 'Newspaper': [newspaper]})
try:
    prediction = float(model.predict(sample)[0])
    st.metric('Predicted Sales', f'{prediction:.2f}')
    st.subheader('TV budget scenarios')
    budgets = sorted(set([0.7, 50.0, 100.0, 150.0, 200.0, 250.0, 296.4, tv]))
    scenarios = pd.DataFrame({'TV': budgets, 'Radio': [radio]*len(budgets), 'Newspaper': [newspaper]*len(budgets)})
    results = pd.DataFrame({'TV Budget': budgets, 'Predicted Sales': model.predict(scenarios).round(2)})
    st.line_chart(results, x='TV Budget', y='Predicted Sales')
    st.dataframe(results, hide_index=True)
except Exception as error:
    st.error(f'Prediction failed: {error}')
    st.stop()

st.info('Educational prototype based on 200 observations. Scenario estimates do not establish causal effects or guarantee future sales.')
st.caption('Reference: https://amanxai.com/2021/05/19/sales-prediction-with-machine-learning/')
