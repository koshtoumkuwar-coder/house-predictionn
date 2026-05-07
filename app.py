# =============================================================================
# DELHI HOUSE PRICE PREDICTION - Streamlit Web Application
# =============================================================================
# Run this app using: streamlit run app.py
# =============================================================================

import streamlit as st
import numpy as np
import pandas as pd
import pickle
import os

# --- Page Configuration ---
st.set_page_config(
    page_title="Delhi House Price Predictor",
    page_icon="🏠",
    layout="centered"
)

# --- Custom CSS for premium styling ---
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
    }
    .main-header h1 {
        color: #1a1a2e;
        font-size: 2.2rem;
    }
    .main-header p {
        color: #555;
        font-size: 1.1rem;
    }
    .prediction-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin: 1rem 0;
    }
    .prediction-box h2 {
        color: white;
        margin-bottom: 0.5rem;
    }
    .prediction-box h1 {
        color: #ffd700;
        font-size: 2.5rem;
    }
    .stButton > button {
        background: linear-gradient(135deg, #667eea, #764ba2);
        color: white;
        font-size: 1.1rem;
        padding: 0.6rem 2rem;
        border: none;
        border-radius: 10px;
        width: 100%;
        cursor: pointer;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #764ba2, #667eea);
    }
    .info-card {
        background: #f8f9fa;
        border-left: 4px solid #667eea;
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# --- Header ---
st.markdown("""
<div class="main-header">
    <h1>🏠 Delhi House Price Predictor</h1>
    <p>Predict house prices in Delhi using Machine Learning</p>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# --- Load Model ---
@st.cache_resource
def load_model():
    """Load the trained model, scaler, and encoders."""
    model_path = os.path.join(os.path.dirname(__file__), 'delhi_house_model.pkl')
    with open(model_path, 'rb') as f:
        data = pickle.load(f)
    return data

# Check if model exists
model_path = os.path.join(os.path.dirname(__file__), 'delhi_house_model.pkl')
if not os.path.exists(model_path):
    st.error("⚠️ Model file not found! Please run the notebook first to generate 'delhi_house_model.pkl'")
    st.stop()

model_data = load_model()
model = model_data['model']
scaler = model_data['scaler']
le_dict = model_data['label_encoders']
feature_cols = model_data['feature_cols']

# --- Get available localities from encoder ---
available_localities = list(le_dict['Locality'].classes_)

# --- Input Form ---
st.subheader("📋 Enter House Details")

col1, col2 = st.columns(2)

with col1:
    area = st.number_input("📐 Area (sq ft)", min_value=100, max_value=25000,
                           value=1200, step=50, help="Total area in square feet")

    bhk = st.selectbox("🛏️ BHK", options=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
                       index=2, help="Number of Bedrooms, Hall, Kitchen")

    bathroom = st.selectbox("🚿 Bathrooms", options=[1, 2, 3, 4, 5, 6, 7],
                            index=1, help="Number of bathrooms")

    furnishing = st.selectbox("🪑 Furnishing",
                              options=['Semi-Furnished', 'Unfurnished', 'Furnished'],
                              help="Furnishing status of the property")

with col2:
    parking = st.selectbox("🚗 Parking Spots", options=[0, 1, 2, 3, 4, 5],
                           index=1, help="Number of parking spots")

    status = st.selectbox("📌 Status",
                          options=['Ready_to_move', 'Almost_ready'],
                          help="Construction status")

    transaction = st.selectbox("💼 Transaction Type",
                               options=['Resale', 'New_Property'],
                               help="Type of transaction")

    property_type = st.selectbox("🏗️ Property Type",
                                 options=['Apartment', 'Builder_Floor'],
                                 help="Type of property")

# Locality selector
locality = st.selectbox("📍 Locality", options=sorted(available_localities),
                        index=sorted(available_localities).index('Saket')
                        if 'Saket' in available_localities else 0,
                        help="Select the locality in Delhi")

st.markdown("---")

# --- Predict Button ---
if st.button("🔮 Predict House Price", use_container_width=True):
    try:
        # Encode categorical inputs
        furnishing_enc = le_dict['Furnishing'].transform([furnishing])[0]
        locality_enc = le_dict['Locality'].transform([locality])[0]
        status_enc = le_dict['Status'].transform([status])[0]
        transaction_enc = le_dict['Transaction'].transform([transaction])[0]
        type_enc = le_dict['Type'].transform([property_type])[0]

        # Derived features
        area_per_room = area / bhk
        bath_bhk_ratio = bathroom / bhk

        # Create feature array
        features = np.array([[area, bhk, bathroom, furnishing_enc, locality_enc,
                              parking, status_enc, transaction_enc, type_enc,
                              area_per_room, bath_bhk_ratio]])

        # Scale and predict
        features_scaled = scaler.transform(features)
        predicted_price = model.predict(features_scaled)[0]
        predicted_price = max(predicted_price, 0)

        # Display result
        if predicted_price >= 10000000:  # 1 Crore
            price_display = f"₹{predicted_price / 10000000:.2f} Crore"
        elif predicted_price >= 100000:  # 1 Lakh
            price_display = f"₹{predicted_price / 100000:.2f} Lakh"
        else:
            price_display = f"₹{predicted_price:,.0f}"

        st.markdown(f"""
        <div class="prediction-box">
            <h2>🎯 Predicted House Price</h2>
            <h1>{price_display}</h1>
            <p>(₹{predicted_price:,.0f})</p>
        </div>
        """, unsafe_allow_html=True)

        # Display input summary
        st.subheader("📊 Input Summary")
        summary_data = {
            'Feature': ['Area', 'BHK', 'Bathrooms', 'Furnishing', 'Locality',
                        'Parking', 'Status', 'Transaction', 'Type'],
            'Value': [f"{area} sq ft", bhk, bathroom, furnishing, locality,
                      parking, status, transaction, property_type]
        }
        st.table(pd.DataFrame(summary_data))

    except Exception as e:
        st.error(f"❌ Error making prediction: {str(e)}")

# --- Footer ---
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #888; padding: 1rem;">
    <p>🤖 Built with Streamlit | Model: Random Forest Regressor</p>
    <p>📊 Dataset: Delhi House Price Dataset (1259 properties)</p>
</div>
""", unsafe_allow_html=True)
