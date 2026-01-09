import pandas as pd

# Load dataset
df = pd.read_csv("E:\ML PROJECT\Crypto_Volatility_Project\scripts\dataset.csv")

# Convert date column (FIXED)
df['date'] = pd.to_datetime(df['date'], dayfirst=True)

# Sort for time series
df = df.sort_values(['date'])

# Handle missing values
df.fillna(method='ffill', inplace=True)

# Save cleaned data
df.to_csv("E:\ML PROJECT\Crypto_Volatility_Project\DATA\cleaned_data.csv", index=False)

print("✅Data preprocessing completed successfully")


