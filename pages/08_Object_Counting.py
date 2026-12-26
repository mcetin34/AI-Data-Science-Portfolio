from pathlib import Path
from threading import Lock

import streamlit as st
import pandas as pd
from PIL import Image, ImageOps

st.set_page_config(page_title='Object Counting', page_icon='📷', layout='wide')
st.title('Object Counting with YOLO')
st.caption('Computer Vision | Pretrained YOLO11n | 80 object classes')
st.write('Upload a photograph to detect and count objects. The model runs on CPU.')

@st.cache_resource
def load_model():
    from ultralytics import YOLO
    weights = Path(__file__).resolve().parents[1] / 'models' / 'yolo11n.pt'
    return YOLO(str(weights) if weights.is_file() else 'yolo11n.pt'), Lock()

uploaded = st.file_uploader('Upload an image', type=['jpg', 'jpeg', 'png', 'webp'])
confidence = st.slider('Minimum confidence score', 0.10, 0.95, 0.25, 0.05)
if uploaded is None:
    st.info('Choose a photograph to begin.')
    st.stop()
try:
    image = ImageOps.exif_transpose(Image.open(uploaded)).convert('RGB')
except Exception:
    st.error('The uploaded file could not be opened as an image.')
    st.stop()

if st.button('Detect and count objects', type='primary'):
    try:
        with st.spinner('Detecting objects...'):
            model, lock = load_model()
            with lock:
                result = model.predict(image, conf=confidence, device='cpu', verbose=False)[0]
                classes = result.boxes.cls.tolist()
                scores = result.boxes.conf.tolist()
                df = pd.DataFrame({'Object': [result.names[int(i)] for i in classes], 'Confidence': scores})
                annotated = result.plot()[:, :, ::-1].copy()
    except Exception as exc:
        st.error(f'Detection failed: {exc}')
        st.stop()
    a, b = st.columns(2)
    a.image(image, caption='Original image', use_container_width=True)
    b.image(annotated, caption='Detected objects', use_container_width=True)
    a, b, c = st.columns(3)
    a.metric('Total detected objects', len(df))
    b.metric('Distinct classes', df['Object'].nunique())
    c.metric('Mean confidence', f"{df['Confidence'].mean():.1%}" if not df.empty else '—')
    if df.empty:
        st.info('No objects detected at this confidence threshold.')
    else:
        counts = df['Object'].value_counts().rename_axis('Object').reset_index(name='Count')
        st.subheader('Object counts')
        st.dataframe(counts, hide_index=True, use_container_width=True)
        st.bar_chart(counts.set_index('Object')['Count'])
        st.subheader('Detection details')
        st.dataframe(df, hide_index=True, use_container_width=True, column_config={'Confidence': st.column_config.NumberColumn(format='%.3f')})
else:
    st.image(image, caption='Original image', width=400)

st.caption('Counts are model detections, not verified ground truth. Objects outside the trained classes or partly hidden may be missed.')
