import pandas as pd
import pickle
import os

# Load model + scaler
MODEL_PATH = os.path.join("saved_mode", "trained_model.pkl")

with open(MODEL_PATH, "rb") as f:
    saved = pickle.load(f)

model = saved[0]
scaler = saved[1]

# Sample input (replace with Streamlit inputs later)
sample = {
    "open": 45000,
    "high": 46000,
    "low": 44500,
    "close": 45500,
    "volume": 1200000
}

# Create DataFrame
sample_df = pd.DataFrame([sample])

# Feature engineering (MUST MATCH TRAINING)
sample_df["price_range"] = sample_df["high"] - sample_df["low"]

# Approximate MA-7 and MA-21 (needed for model, but not directly in sample)
# For a single prediction, we can use a proxy or assume current values.
# Let's use the 'close' price as a simple proxy for MA-7 and MA-21 for this example.
sample_df['ma_7'] = sample_df['close']
# sample_df['ma_21'] = sample_df['close']

# Feature order MUST MATCH training
features = [
    'open', 'high', 'low', 'close',
    'volume', 'price_range', 'ma_7'#'ma_21'
]

sample_df = sample_df[features]

# Scale
sample_scaled = scaler.transform(sample_df)

# Predict
prediction = model.predict(sample_scaled)

print("Predicted Volatility:", prediction[0])
