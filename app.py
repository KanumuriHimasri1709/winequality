import streamlit as st
import numpy as np
import pandas as pd
import pickle

# ==============================
# Page Configuration
# ==============================
st.set_page_config(
    page_title="🍷 Wine Quality Predictor",
    page_icon="🍷",
    layout="centered"
)

# ==============================
# Custom CSS (Background Image + Slider Color)
# ==============================
st.markdown("""
<style>

/* App Background Image */
.stApp {
    background-image: url("https://images.unsplash.com/photo-1568213816046-0ee1c42bd559");
    background-size: cover;
    background-position: center;
    background-attachment: fixed;
}

/* Main Content Card */
.block-container {
    background-color: rgba(255, 255, 255, 0.93);
    border-radius: 20px;
    padding: 30px;
}

/* Title */
h1 {
    color: #4b0033;
    text-align: center;
}

/* Sidebar Background */
section[data-testid="stSidebar"] {
    background-color: #f2f0ff;
}

/* Slider Track Color */
div[data-baseweb="slider"] > div > div {
    background: linear-gradient(to right, #6a11cb, #2575fc);
}

/* Slider Thumb Color */
div[data-baseweb="slider"] span {
    background-color: #4b0082 !important;
}

/* Slider Value Text */
.css-1kq5v5z {
    color: #4b0082 !important;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)

# ==============================
# Title
# ==============================
st.markdown("<h1>🍷 Wine Quality Prediction</h1>", unsafe_allow_html=True)
st.write("Predict the **quality of red wine** using Machine Learning 🍇")

# ==============================
# Load Model & Scaler
# ==============================
@st.cache_resource
def load_models():
    scaler = pickle.load(open("scaler_model.sav", "rb"))
    model = pickle.load(open("finalized_model.sav", "rb"))
    return scaler, model

scaler, model = load_models()

# ==============================
# Sidebar Inputs
# ==============================
st.sidebar.header("🍾 Wine Chemical Properties")

fixed_acidity = st.sidebar.slider("Fixed Acidity", 4.0, 16.0, 7.4)
volatile_acidity = st.sidebar.slider("Volatile Acidity", 0.1, 1.6, 0.7)
citric_acid = st.sidebar.slider("Citric Acid", 0.0, 1.0, 0.0)
residual_sugar = st.sidebar.slider("Residual Sugar (log)", 0.0, 2.0, 0.64)
chlorides = st.sidebar.slider("Chlorides (log)", -4.0, 0.0, -2.3)
free_sulfur = st.sidebar.slider("Free Sulfur Dioxide (log)", 0.0, 4.0, 3.0)
total_sulfur = st.sidebar.slider("Total Sulfur Dioxide (log)", 0.0, 6.0, 4.5)
density = st.sidebar.slider("Density", 0.990, 1.005, 0.996)
ph = st.sidebar.slider("pH", 2.5, 4.5, 3.3)
sulphates = st.sidebar.slider("Sulphates (log)", -2.0, 2.0, 0.5)
alcohol = st.sidebar.slider("Alcohol (%)", 8.0, 15.0, 10.5)

# ==============================
# Input DataFrame
# ==============================
input_data = pd.DataFrame({
    "fixed acidity": [fixed_acidity],
    "volatile acidity": [volatile_acidity],
    "citric acid": [citric_acid],
    "residual sugar": [residual_sugar],
    "chlorides": [chlorides],
    "free sulfur dioxide": [free_sulfur],
    "total sulfur dioxide": [total_sulfur],
    "density": [density],
    "pH": [ph],
    "sulphates": [sulphates],
    "alcohol": [alcohol]
})

# ==============================
# Prediction
# ==============================
if st.button("🔍 Predict Wine Quality"):
    scaled_input = scaler.transform(input_data)
    prediction = int(model.predict(scaled_input)[0])
    probability = np.max(model.predict_proba(scaled_input)) * 100

    st.subheader("🔍 Prediction Result")
    st.write(f"🍷 **Predicted Quality Score:** `{prediction}`")
    st.write(f"📊 **Model Confidence:** `{probability:.2f}%`")

    # Quality Category
    if prediction <= 4:
        st.error("❌ **Poor Quality Wine**")
        st.markdown("Reason: High volatile acidity and low alcohol.")
    elif prediction <= 6:
        st.warning("⚠️ **Average Quality Wine**")
        st.markdown("Reason: Balanced but not premium.")
    else:
        st.success("⭐ **Good Quality Wine**")
        st.balloons()
        st.markdown("Reason: Low acidity, good alcohol and sulphates.")

# ==============================
# Footer
# ==============================
st.markdown("---")
st.markdown(
    "<center>Developed by <b>HIMA SRI</b> | ML Wine Quality Project 🍇</center>",
    unsafe_allow_html=True
)
