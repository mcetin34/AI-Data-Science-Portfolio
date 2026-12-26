from pathlib import Path
from xgboost import XGBRegressor
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Product Demand Prediction', layout='wide')
st.title('Product Demand Prediction')
st.caption('Regression | XGBoost | Pricing & Discount Analytics')
st.write('Estimate sales quantities for different selling prices and discount scenarios.')
a, b, c = st.columns(3)
a.metric('R²', '0.4645')
b.metric('RMSE', '41.86 units')
c.metric('MAE', '24.83 units')
st.caption('Notebook evaluation results; the test split was also used for model selection.')

model_path = Path(__file__).resolve().parents[1] / 'models' / 'product_demand_model.json'

@st.cache_resource
def load_model(path):
    model = XGBRegressor()
    model.load_model(str(path))
    return model

if not model_path.is_file():
    st.warning('Model file missing. Add product_demand_model.json to the models folder.')
    st.stop()

try:
    model = load_model(model_path)
except Exception as error:
    st.error(f'Model could not be loaded: {error}')
    st.stop()

st.subheader('Demand simulator')
base = st.number_input('Base Price', min_value=61.275, max_value=562.1625, value=200.0, step=1.0, format='%.4f')
discount = st.slider('Discount Rate (%)', 0, 80, 10)
price = base * (1 - discount / 100)
st.metric('Selling Price', f'{price:.2f}')
if not 41.325 <= price <= 562.1625:
    st.warning('Selling price is outside the observed data range. Choose another scenario.')
else:
    sample = pd.DataFrame({'Total Price': [price], 'Base Price': [base], 'Discount Rate': [discount]})
    prediction = float(model.predict(sample)[0])
    st.metric('Predicted Units Sold', f'{max(0, round(prediction)):,}')

st.subheader('Compare discount scenarios')
rates = list(range(0, 81, 10))
scenarios = pd.DataFrame({'Total Price': [base * (1 - r / 100) for r in rates], 'Base Price': [base]*len(rates), 'Discount Rate': rates})
scenarios = scenarios[scenarios['Total Price'].between(41.325, 562.1625)].copy()
scenarios['Predicted Units Sold'] = model.predict(scenarios).clip(min=0).round().astype(int)
st.dataframe(scenarios, hide_index=True)
st.bar_chart(scenarios.set_index('Discount Rate')['Predicted Units Sold'])
st.info('These estimates do not establish the causal effect of discounts. Product identity, seasonality and stock availability are not modeled. Even in-range prices may represent unfamiliar combinations.')
st.caption('Reference: https://amanxai.com/2021/11/22/product-demand-prediction-with-machine-learning/')
