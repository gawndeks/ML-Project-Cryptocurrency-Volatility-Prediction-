from flask import Flask, request, jsonify
import pandas as pd
import pickle

app = Flask(__name__)

# Load model and scaler
with open("trained_model.pkl", "rb") as f:
    model, scaler = pickle.load(f)

@app.route("/")
def home():
    return "Flask API is running! Use POST /predict to get volatility prediction."


@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    # Extract required values
    open_price = data.get("open")
    high_price = data.get("high")
    low_price = data.get("low")
    close_price = data.get("close")
    volume = data.get("volume")

    # Derived features
    price_range = high_price - low_price
    ma_7 = (open_price + high_price + low_price + close_price) / 4
    ma_21 = (open_price + high_price + low_price + close_price) / 4

    # Feature order (same as training)
    feature_names = [
        'open', 'high', 'low', 'close',
        'volume', 'price_range', 'ma_7', 'ma_21'
    ]

    values = [
        open_price, high_price, low_price, close_price,
        volume, price_range, ma_7, ma_21
    ]

    input_df = pd.DataFrame([values], columns=feature_names)

    scaled_input = scaler.transform(input_df)
    result = model.predict(scaled_input)

    return jsonify({"predicted_volatility": float(result[0])})

if __name__ == "__main__":
    app.run(debug=True)
