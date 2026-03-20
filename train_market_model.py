import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib
from sklearn.preprocessing import LabelEncoder
import numpy as np

# Load cleaned CSV (header row = row 2)
df = pd.read_csv("market_data.csv", header=2)

# Replace "-" with NaN
df = df.replace("-", np.nan)

# Convert numeric columns to float
numeric_cols = [
    "MSP (Rs./Quintal) 2025-26",
    "Price on 17 Nov, 2025",
    "Price on 16 Nov, 2025",
    "Price on 15 Nov, 2025"
]

for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Drop missing rows
df = df.dropna()

# Label encode commodity
le = LabelEncoder()
df["Commodity_encoded"] = le.fit_transform(df["Commodity"])

# Define features & target
X = df[[
    "Commodity_encoded",
    "MSP (Rs./Quintal) 2025-26",
    "Price on 17 Nov, 2025",
    "Price on 16 Nov, 2025"
]]

y = df["Price on 15 Nov, 2025"]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestRegressor()
model.fit(X_train, y_train)

# Save model & encoder
joblib.dump(model, "market_price_model.pkl")
joblib.dump(le, "label_encoder.pkl")

print("Model trained & saved successfully!")
