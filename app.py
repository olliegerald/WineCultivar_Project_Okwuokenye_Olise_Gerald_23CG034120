# app.py
import os
import joblib
import numpy as np
import streamlit as st

st.set_page_config(page_title="Wine Cultivar Predictor", page_icon="🍷", layout="centered")

st.title("🍷 Wine Cultivar Origin Prediction System")
st.caption("Educational project — predicts wine cultivar (class) from chemical properties.")

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "wine_cultivar_model.pkl")

@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model file not found at: {MODEL_PATH}\n"
            "Run: python -m model.model_development (from project root) to generate it."
        )
    payload = joblib.load(MODEL_PATH)
    return payload["pipeline"], payload["selected_features"], payload["class_names"]

pipeline, selected_features, class_names = load_model()

st.subheader("Enter Wine Chemical Properties")

# Default values (reasonable mid-range)
defaults = {
    "alcohol": 13.0,
    "malic_acid": 2.0,
    "alcalinity_of_ash": 20.0,
    "magnesium": 100.0,
    "flavanoids": 2.0,
    "proline": 800.0,
}

inputs = {}
c1, c2 = st.columns(2)

with c1:
    inputs["alcohol"] = st.number_input("alcohol", value=float(defaults["alcohol"]), min_value=0.0, step=0.1)
    inputs["malic_acid"] = st.number_input("malic_acid", value=float(defaults["malic_acid"]), min_value=0.0, step=0.1)
    inputs["alcalinity_of_ash"] = st.number_input("alcalinity_of_ash", value=float(defaults["alcalinity_of_ash"]), min_value=0.0, step=0.1)

with c2:
    inputs["magnesium"] = st.number_input("magnesium", value=float(defaults["magnesium"]), min_value=0.0, step=1.0)
    inputs["flavanoids"] = st.number_input("flavanoids", value=float(defaults["flavanoids"]), min_value=0.0, step=0.1)
    inputs["proline"] = st.number_input("proline", value=float(defaults["proline"]), min_value=0.0, step=10.0)

x = np.array([[inputs[f] for f in selected_features]], dtype=float)

if st.button("Predict Cultivar", type="primary"):
    pred_class = int(pipeline.predict(x)[0])
    pred_label = class_names[pred_class]

    # Probabilities (Logistic Regression supports predict_proba)
    proba = pipeline.predict_proba(x)[0]
    confidence = float(proba[pred_class])

    st.success(f"Predicted Origin/Class: **{pred_label}**")
    st.info(f"Confidence (probability): **{confidence:.2%}**")

    st.markdown("---")
    st.write("**Note:** This is a student project for educational use only.")
