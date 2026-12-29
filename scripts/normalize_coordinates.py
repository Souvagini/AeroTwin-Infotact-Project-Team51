import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

data = pd.DataFrame({
    "x": [-100, 0, 50, 100],
    "y": [-20, 0, 10, 20],
    "z": [0, 100, 300, 500],
    "t": [0, 2, 5, 10]
})

columns = ["x", "y", "z", "t"]

scaler = MinMaxScaler(feature_range=(-1, 1))

data_normalized = data.copy()

data_normalized[columns] = scaler.fit_transform(
    data[columns]
)

print("Original coordinates:")
print(data)

print("\nNormalized coordinates:")
print(data_normalized)

data_normalized.to_csv(
    "normalized_demo_coordinates.csv",
    index=False
)
