import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np
import os

# ===================== 🎨 THEME SETTINGS =====================
BG_GRADIENT = "linear-gradient(135deg, #e6f2ff, #ffffff)"
PRIMARY_COLOR = "#1f4e79"
ACCENT_COLOR = "#4CAF50"
TEXT_COLOR = "#333"
TITLE_TEXT = "🐾 Animal Classification System"
SUBTITLE_TEXT = "AI-powered animal detection system"
# ============================================================

# Page config
st.set_page_config(page_title="Animal Classifier", page_icon="🐾", layout="centered")

# Custom CSS
st.markdown(f"""
<style>
.stApp {{
    background: {BG_GRADIENT};
}}

/* Navbar */
.navbar {{
    background-color: {PRIMARY_COLOR};
    padding: 10px;
    border-radius: 10px;
    text-align: center;
    color: white;
    font-size: 20px;
    font-weight: bold;
}}

/* Title */
.title {{
    text-align: center;
    font-size: 40px;
    color: {PRIMARY_COLOR};
    font-weight: bold;
    margin-top: 10px;
}}

/* Subtitle */
.subtitle {{
    text-align: center;
    font-size: 18px;
    color: {TEXT_COLOR};
    margin-bottom: 20px;
}}

/* Card */
.card {{
    background: white;
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.1);
}}

/* Prediction text */
.prediction {{
    text-align: center;
    font-size: 20px;
    font-weight: bold;
    color: {PRIMARY_COLOR};
}}

/* Footer */
.footer {{
    text-align: center;
    margin-top: 30px;
    font-size: 14px;
    color: gray;
}}
</style>
""", unsafe_allow_html=True)

# Navbar
st.markdown(f"<div class='navbar'>🤖 AI Animal Classifier</div>", unsafe_allow_html=True)

# Title
st.markdown(f"<div class='title'>{TITLE_TEXT}</div>", unsafe_allow_html=True)
st.markdown(f"<div class='subtitle'>{SUBTITLE_TEXT}</div>", unsafe_allow_html=True)

# Load model
model = tf.keras.models.load_model("animal_classifier.h5")

# Class names
class_names = sorted(os.listdir("dataset/train"))

# Upload section (card style)
st.markdown("<div class='card'>", unsafe_allow_html=True)
uploaded_file = st.file_uploader("📤 Upload an image", type=["jpg","png","jpeg"])
st.markdown("</div>", unsafe_allow_html=True)

if uploaded_file is not None:
    image = Image.open(uploaded_file)

    # Center image
    col1, col2, col3 = st.columns([1,2,1])
    with col2:
        st.image(image, use_container_width=True)

    # Preprocess
    img = image.resize((150,150))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    # Prediction
    with st.spinner("🔍 Analyzing image..."):
        prediction = model.predict(img_array, verbose=0)[0]

    top_indices = prediction.argsort()[-3:][::-1]

    st.markdown("<h3 style='text-align:center;'>🎯 Prediction Results</h3>", unsafe_allow_html=True)

    for i in top_indices:
        label = class_names[i]
        confidence = prediction[i]

        st.markdown(f"<div class='prediction'>{label} — {confidence*100:.2f}%</div>", unsafe_allow_html=True)
        st.progress(float(confidence))

    st.success("✅ Prediction completed successfully!")

# Footer
st.markdown("<div class='footer'>Chirag_Patil/9970644504</div>", unsafe_allow_html=True)