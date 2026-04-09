import streamlit as st
import numpy as np
import pickle
import pandas as pd

# ------------------ PAGE CONFIG ------------------
st.set_page_config(page_title="Customer Segmentation", layout="centered")

# ------------------ LOAD MODEL ------------------
@st.cache_resource
def load_model():
    with open("customer_segmentation_model.pkl", "rb") as file:
        kmeans = pickle.load(file)
    with open("scaler.pkl", "rb") as file:
        scaler = pickle.load(file)
    return kmeans, scaler

kmeans, scaler = load_model()

# ------------------ TITLE ------------------
st.title("🛒 Customer Segmentation Prediction")
st.write("Enter customer details to find the segment")

# ------------------ INPUT ------------------
income = st.slider("💰 Annual Income", 20000, 120000, 50000)
spending = st.slider("🛍️ Spending Score", 1, 100, 50)

# ------------------ BUTTON ------------------
if st.button("Predict Customer Segment"):

    # Convert to DataFrame
    sample = pd.DataFrame([[income, spending]],
                          columns=['Annual_Income', 'Spending_Score'])

    # Scale input
    sample_scaled = scaler.transform(sample)

    # Predict
    prediction = kmeans.predict(sample_scaled)
    cluster = int(prediction[0])

    # Cluster names (optional)
    cluster_names = {
        0: "💎 High Value Customer",
        1: "🪙 Low Value Customer",
        2: "📊 Average Customer",
        3: "🔥 High Spender"
    }

    # Output
    st.success(f"Predicted Cluster: {cluster}")
    st.success(f"Customer Type: {cluster_names.get(cluster, 'Unknown')}")
