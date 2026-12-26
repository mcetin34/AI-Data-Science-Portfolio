import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(page_title='Spam Detection', page_icon='✉️', layout='wide')
st.title('Spam Detection')
st.caption('Natural Language Processing | TF-IDF | Logistic Regression')
st.info('This educational model was trained on English SMS messages. Predictions are not guaranteed and may be unreliable for other languages or email.')
a, b, c = st.columns(3)
a.metric('Dataset messages', '5,158')
b.metric('Test accuracy', '97.77%')
c.metric('Spam F1', '91.19%')
st.caption('Notebook results: the same held-out set was used for model selection.')

MODEL_PATH = Path(__file__).resolve().parents[1] / 'models' / 'spam_detection_model.pkl'

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

if not MODEL_PATH.is_file():
    st.error('Model file missing: models/spam_detection_model.pkl')
    st.stop()
try:
    model = load_model()
except Exception as exc:
    st.error(f'Unable to load model: {exc}')
    st.stop()

st.subheader('Analyze a message')
message = st.text_area('Enter an English SMS message', placeholder='Congratulations! You won a free prize. Claim now!', height=150)
if st.button('Analyze message', type='primary'):
    if not message.strip():
        st.warning('Please enter a message.')
    else:
        prediction = int(model.predict([message])[0])
        probabilities = dict(zip(model.classes_, model.predict_proba([message])[0]))
        if prediction == 1:
            st.warning('Prediction: SPAM')
        else:
            st.success('Prediction: HAM (legitimate message)')
        a, b = st.columns(2)
        a.metric('Ham model probability', f'{probabilities[0]:.2%}')
        b.metric('Spam model probability', f'{probabilities[1]:.2%}')
        st.caption('Model probabilities are not independently calibrated.')

st.subheader('Model comparison')
st.dataframe(pd.DataFrame({'Model': ['Logistic Regression', 'Multinomial Naive Bayes'], 'Accuracy': [0.977713, 0.955426], 'Spam Precision': [0.894737, 1.0], 'Spam Recall': [0.929688, 0.640625], 'Spam F1': [0.911877, 0.780952]}), hide_index=True)
