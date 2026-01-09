import pandas as pd
import numpy as np
import os

df = pd.read_csv("E:\ML PROJECT\Crypto_Volatility_Project\DATA\cleaned_data.csv")

# Log return
df['log_return'] = np.log(df['close'] / df['close'].shift(1))

# Volatility (7-day rolling std)
df['volatility'] = (
    df['log_return']
      .rolling(7)
      .std()
)

# Feature engineering
df['price_range'] = df['high'] - df['low']
# df['volume_ratio'] = df['volume'] / df['market_cap'] # Removed due to KeyError
df['ma_7'] = (
    df['close']
      .rolling(7)
      .mean()
)

df.dropna(inplace=True)

# Create the directory if it doesn't exist
os.makedirs('DATA', exist_ok=True)
df.to_csv("DATA/final_data.csv", index=False)

print("✅ Feature engineering completed successfully")