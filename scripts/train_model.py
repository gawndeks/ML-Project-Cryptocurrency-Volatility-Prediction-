import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import os # Import os module for path checking
import numpy as np # Import numpy for square root

# Load data
file_path = "final_data.csv"
if not os.path.exists(file_path):
    raise FileNotFoundError(f"The file '{file_path}' was not found. Please ensure the preceding cell for feature engineering (cell ziVW1obx9xil, which creates this file) has been executed successfully.")
df = pd.read_csv(file_path)

features = [
    'open', 'high', 'low', 'close',
    'volume',
    'price_range', 'ma_7'
]


X = df[features]
y = df['volatility']

# Scaling
s_scaler = StandardScaler()
X_scaled = s_scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, shuffle=False
)

# Model
model = RandomForestRegressor(
    n_estimators=200,
    max_depth=15,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluation
y_pred = model.predict(X_test)
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2 Score:", r2_score(y_test, y_pred))

# Save model & scaler
model_save_dir = "saved_mode"
os.makedirs(model_save_dir, exist_ok=True) # Ensure directory exists before saving
with open(os.path.join(model_save_dir, "trained_model.pkl"), "wb") as f:
    pickle.dump((model, s_scaler), f)

print("✅ Model trained & saved successfully")