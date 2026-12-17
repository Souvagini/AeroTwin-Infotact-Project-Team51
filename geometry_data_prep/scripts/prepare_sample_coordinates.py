import numpy as np
import pandas as pd

#sample spatial coordinates
coordinates = np.array([
    [0.12, 0.25, 0.08],
    [0.18, 0.30, 0.11],
    [0.15, 0.35, 0.14],
    [0.20, 0.40, 0.12],
    [0.25, 0.45, 0.16],
    [0.30, 0.50, 0.18],
    [0.35, 0.55, 0.20],
    [0.40, 0.60, 0.22],
    [0.45, 0.65, 0.25],
    [0.50, 0.70, 0.28]
])

df = pd.DataFrame(
    coordinates,
    columns=["x", "y", "z"]
)

print("Sample Spatial Coordinate Dataset")
print(df)

print("Dataset Information:")
print(df.info())

