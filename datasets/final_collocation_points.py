import numpy as np
import pandas as pd

np.random.seed(42)

number_of_points = 1000

x = np.random.uniform(-2, 2, number_of_points)
y = np.random.uniform(-1, 1, number_of_points)
z = np.random.uniform(0, 10, number_of_points)

t = np.random.uniform(0, 10, number_of_points)

dataset = pd.DataFrame({
    "x": x,
    "y": y,
    "z": z,
    "t": t,
    "point_type": "demo"
})

dataset.to_csv(
    "final_demo_coordinate_dataset.csv",
    index=False
)

print(dataset.head())
print("\nDataset shape:", dataset.shape)
print("\nMissing values:")
print(dataset.isnull().sum())
