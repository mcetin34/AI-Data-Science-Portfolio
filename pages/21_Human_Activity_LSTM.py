from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np

def predict(X, w):
    X = np.asarray(X, dtype=np.float32)
    if X.ndim != 3 or X.shape[1:] != (128, 9) or not np.isfinite(X).all():
        raise ValueError('Expected finite input with shape (samples, 128, 9).')
    h = np.zeros((len(X), 64), dtype=np.float32)
    c = np.zeros_like(h)
    def sigmoid(z):
        return 1 / (1 + np.exp(-np.clip(z, -80, 80)))
    for t in range(128):
        i, f, g, o = np.split(X[:, t] @ w['W'] + h @ w['U'] + w['b'], 4, axis=1)
        c = sigmoid(f) * c + sigmoid(i) * np.tanh(g)
        h = sigmoid(o) * np.tanh(c)
    logits = np.maximum(h @ w['D'] + w['d'], 0) @ w['O'] + w['o']
    exp = np.exp(logits - logits.max(axis=1, keepdims=True))
    return exp / exp.sum(axis=1, keepdims=True)

ROOT = Path(__file__).resolve().parents[1]
st.title('Human Activity Recognition with LSTM')
st.caption('Smartphone inertial signals | UCI HAR | Six activities')
@st.cache_data
def load_assets():
    with np.load(ROOT / 'models' / 'har_inference.npz', allow_pickle=False) as f:
        w = dict(f)
    with np.load(ROOT / 'data' / 'har_test_data.npz', allow_pickle=False) as f:
        return w, f['X_test'], f['y_test']
w, X, y = load_assets()
labels = w['labels'].tolist()
sensors = w['sensors'].tolist()
cols = st.columns(4)
for col, name, value in zip(cols, ['Accuracy','Macro precision','Macro recall','Macro F1'], ['89.65%','90.06%','89.85%','89.83%']):
    col.metric(name,value)
st.subheader('Explore a held-out sensor window')
activity = st.selectbox('Actual activity', labels)
indices = np.flatnonzero(y == labels.index(activity))
idx = st.selectbox('Test sample index', indices.tolist())
signal = X[idx]
st.line_chart(pd.DataFrame(signal[:,3:6], columns=sensors[3:6]))
prob = predict(signal[None], w)[0]
chosen = labels[int(prob.argmax())]
st.metric('Predicted activity', chosen)
st.write('Actual activity:', activity)
st.bar_chart(pd.DataFrame({'Activity':labels,'Model score':prob}).set_index('Activity'))
st.caption('Scores are softmax outputs, not calibrated confidence. This is an offline test-window demo, not live smartphone tracking.')
st.subheader('Original test confusion matrix')
st.dataframe(pd.DataFrame([[440, 46, 10, 0, 0, 0], [12, 458, 1, 0, 0, 0], [5, 10, 405, 0, 0, 0], [2, 1, 0, 379, 109, 0], [3, 0, 0, 79, 450, 0], [0, 27, 0, 0, 0, 510]],index=labels,columns=labels))
st.caption('Source: UCI Human Activity Recognition Using Smartphones, DOI 10.24432/C54S4K.')
