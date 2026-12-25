import numpy as np
import pandas as pd
x_min, x_max = -2, 2
y_min, y_max = -1, 1
z_min, z_max = 0, 10

number_of_points = 1000

x = np.random.uniform(x_min, x_max, number_of_points)
y = np.random.uniform(y_min, y_max, number_of_points)
z = np.random.uniform(z_min, z_max, number_of_points)

t = np.random.uniform(0, 10, number_of_points)

data = pd.DataFrame({
    "x": x,
    "y": y,
    "z": z,
    "t": t
})

data.to_csv(
    "demo_collocation_points.csv",
    index=False
)

print(data.head())
print("Total points:", len(data))
