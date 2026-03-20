import pandas as pd

df = pd.read_csv("market_data.csv", header=2)
print(df.head())
print(df.columns)
