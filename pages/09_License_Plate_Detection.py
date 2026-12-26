import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from io import BytesIO

st.set_page_config(page_title='License Plate Detection', page_icon='🚘', layout='wide')
st.title('License Plate Detection')
st.caption('Computer Vision | OpenCV | Pretrained Haar Cascade')
st.warning('This classifier was designed for Russian-style plates. Other plate types may be missed or incorrectly detected. OCR is not included.')

@st.cache_resource
def load_model():
    return cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_russian_plate_number.xml')

model = load_model()
if model.empty():
    st.error('The OpenCV plate classifier could not be loaded.')
    st.stop()

uploaded = st.file_uploader('Upload a vehicle image', type=['jpg', 'jpeg', 'png', 'webp'])
left, right = st.columns(2)
scale = left.slider('Scale factor', 1.05, 1.50, 1.10, 0.05, help='Smaller values examine more image scales.')
neighbors = right.slider('Minimum neighbors', 1, 10, 5, help='Lower values may increase false detections.')
if uploaded is None:
    st.info('Upload an image to start detection.')
    st.stop()
try:
    with Image.open(uploaded) as source:
        img = np.array(ImageOps.exif_transpose(source).convert('RGB'))
except (OSError, ValueError, Image.DecompressionBombError):
    st.error('Unable to read the uploaded image.')
    st.stop()

# Detect candidate plate regions in grayscale.
gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
plates = model.detectMultiScale(gray, scaleFactor=scale, minNeighbors=neighbors)
img_copy = img.copy()
plate_images = []
for x, y, w, h in plates:
    cv2.rectangle(img_copy, (x, y), (x+w, y+h), (0, 255, 0), 3)
    plate_images.append(img[y:y+h, x:x+w])

st.metric('Candidate plate regions', len(plates))
a, b = st.columns(2)
a.image(img, caption='Original image', use_container_width=True)
b.image(img_copy, caption='Detected regions', use_container_width=True)
if not len(plates):
    st.info('No plate candidates detected. Try a clearer image or adjust the parameters.')
else:
    st.subheader('Cropped candidate regions')
    st.caption('Visually verify each detection. A bounding box does not guarantee a correct plate detection.')
    for i, plate in enumerate(plate_images):
        st.image(plate, caption=f'Candidate {i+1}')
        buffer = BytesIO()
        Image.fromarray(plate).save(buffer, format='PNG')
        st.download_button(f'Download candidate {i+1}', buffer.getvalue(), file_name=f'plate_{i+1}.png', mime='image/png', key=f'plate_{i}')
