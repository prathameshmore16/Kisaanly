import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle

# Load your dataset
df = pd.read_csv("market_data.csv")

# Convert crop names into numbers
df["crop"] = df["crop"].astype("category").cat.codes

# Select features and target
X = df[["crop", "month", "year"]]
y = df["price"]

# Train simple model
model = LinearRegression()
model.fit(X, y)

# Save model
pickle.dump(model, open("price_model.pkl", "wb"))

print("Model trained successfully!")
