import pandas as pd

df = pd.read_csv("data\processed\sarcasm_cleaned.csv")
print("Shape of dataset:", df.shape)
print("Number of samples:", len(df))
print("Columns:", df.columns.tolist())
