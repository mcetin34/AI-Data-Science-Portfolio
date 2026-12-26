from pathlib import Path
import joblib
import pandas as pd
import sklearn
import streamlit as st

st.set_page_config(page_title='Delivery Time Prediction', layout='wide')
st.title('Food Delivery Time Prediction')
st.caption('Regression | Gradient Boosting | Logistics Analytics')
st.write('Estimate delivery times using courier, distance, vehicle and traffic information.')
a, b, c = st.columns(3)
a.metric('R²', '0.6315')
b.metric('RMSE', '5.68 min')
c.metric('MAE', '4.50 min')
st.caption('Preliminary notebook results: imputation preceded the split, and the holdout was used for model selection.')

model_path = Path(__file__).resolve().parents[1] / 'models' / 'delivery_time_model.pkl'

@st.cache_resource
def load_model(path):
    return joblib.load(path)

if not model_path.is_file():
    st.warning('Add delivery_time_model.pkl to the models folder.')
    st.stop()
if sklearn.__version__ != '1.6.1':
    st.error(f'This model was trained with scikit-learn 1.6.1; installed: {sklearn.__version__}. Match the training version first.')
    st.stop()
try:
    model = load_model(model_path)
except Exception as error:
    st.error(f'Model could not be loaded: {error}')
    st.stop()

st.subheader('Delivery simulator')
a, b = st.columns(2)
with a:
    age = st.number_input('Courier Age', 15, 50, 30)
    rating = st.number_input('Courier Rating', 1.0, 5.0, 4.5, step=0.1)
    distance = st.number_input('Straight-line Distance (km)', 1.47, 20.96, 10.0, step=0.1)
with b:
    vehicle = st.selectbox('Vehicle Condition (code)', [0, 1, 2, 3], index=2)
    multiple = st.selectbox('Multiple Deliveries', [0, 1, 2, 3], index=1)
    traffic_map = {'Low': 0, 'Medium': 1, 'High': 2, 'Jam': 3}
    traffic = st.selectbox('Traffic Density', list(traffic_map), index=2)

sample = pd.DataFrame({
    'Delivery_person_Age': [age],
    'Delivery_person_Ratings': [rating],
    'Distance_KM': [distance],
    'Vehicle_condition': [vehicle],
    'multiple_deliveries': [multiple],
    'Road_traffic_density': [traffic_map[traffic]]
})
try:
    prediction = float(model.predict(sample)[0])
    st.metric('Predicted Delivery Time', f'{prediction:.1f} min')
    st.subheader('Compare traffic scenarios')
    scenarios = pd.concat([sample] * 4, ignore_index=True)
    scenarios['Road_traffic_density'] = list(traffic_map.values())
    results = pd.DataFrame({
        'Traffic Density': list(traffic_map),
        'Predicted Delivery Time (min)': model.predict(scenarios).round(1)
    })
    st.dataframe(results, hide_index=True)
    st.bar_chart(results.set_index('Traffic Density'))
except Exception as error:
    st.error(f'Prediction failed: {error}')
    st.stop()

st.info('Scenario estimates are not causal effects or delivery guarantees. Distance is straight-line, not road distance. Inputs must be known at prediction time.')
st.caption('Reference: https://amanxai.com/2023/01/02/food-delivery-time-prediction-using-python/')
