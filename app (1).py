import streamlit as st
import numpy as np
import cv2
from tensorflow.keras.models import load_model

st.set_page_config(page_title="Bloodstain Pattern Analysis", layout="centered")

st.title("🩸 Bloodstain Pattern Analysis System")
st.write("Multi-input CNN for stain classification and angle estimation")

# Load model
model = load_model("bloodstain_multiinput_model.h5")

# Upload image
uploaded_file = st.file_uploader("Upload bloodstain image", type=["jpg","png","jpeg"])

# Geometry inputs
area = st.slider("Stain Area", 0.0, 5000.0, 1000.0)
elong = st.slider("Elongation Ratio", 0.0, 5.0, 1.5)

if uploaded_file:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)
    img = cv2.resize(img, (128,128))
    img = img / 255.0
    img = img.reshape(1,128,128,1)

    geo = np.array([[area, elong]])

    class_pred, angle_pred = model.predict([img, geo])

    class_id = np.argmax(class_pred)
    angle_id = np.argmax(angle_pred)

    class_map = ["Passive", "Projected", "Cast-off", "Impact"]
    angle_bins = ["0–15°", "15–30°", "30–45°", "45–60°", "60–75°"]

    st.success("Prediction Results")
    st.write("🩸 **Bloodstain Type:**", class_map[class_id])
    st.write("📐 **Angle of Impact:**", angle_bins[angle_id])
