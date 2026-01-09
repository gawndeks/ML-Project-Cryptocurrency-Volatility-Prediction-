# 5
import streamlit as st
import pandas as pd
import pickle # Changed from joblib

# Load model and scaler from the correct path
with open("trained_model.pkl", "rb") as f:
    model, scaler = pickle.load(f)

st.title("🚀 Crypto Volatility Prediction App")

open_price = st.number_input("Open Price")
high_price = st.number_input("High Price")
low_price = st.number_input("Low Price")
close_price = st.number_input("Close Price")
volume = st.number_input("Volume")

if st.button("Predict Volatility"):
    # The model was trained with 'open', 'high', 'low', 'close', 'volume', 'price_range', 'ma_7', 'ma_21'.
    # The Streamlit app must provide all these features.
    # For a quick fix, we'll calculate 'price_range' and use placeholders for 'ma_7' and 'ma_21'.
    # In a real application, you would need a more robust way to obtain or calculate these.

    price_range = high_price - low_price
    # Using simple average as placeholders for rolling means (ma_7, ma_21)
    # This is a simplification and not truly representative of moving averages.
    ma_7 = (open_price + high_price + low_price + close_price) / 4
    # ma_21 = (open_price + high_price + low_price + close_price) / 4

    feature_names = [
        'open', 'high', 'low', 'close',
        'volume', 'price_range', 'ma_7' #'ma_21'
    ]

    data_values = [
        open_price, high_price, low_price, close_price,
        volume, price_range, ma_7 #ma_21
    ]

    # Create a DataFrame to pass to the scaler, matching the feature names used during training
    input_df = pd.DataFrame([data_values], columns=feature_names)

    # Scale the input data
    scaled_input = scaler.transform(input_df)

    result = model.predict(scaled_input)
    st.success(f"📊 Predicted Volatility: {result[0]}")