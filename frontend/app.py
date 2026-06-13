import streamlit as st
import requests
from PIL import Image
import os

st.title("🐶🐱 Cat vs Dog Classifier")

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000/predict"
)

uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # show image
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    # send to backend
    files = {"file": uploaded_file.getvalue()}

    if st.button("Predict"):
        response = requests.post(API_URL, files=files)

        if response.status_code == 200:
            result = response.json()

            st.success(f"Prediction: {result['label']}")
            st.info(f"Confidence: {result['confidence']:.4f}")
        else:
            st.error("Error calling API")