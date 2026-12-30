import trimesh
import pandas as pd

mesh = trimesh.creation.icosphere(
    subdivisions=3,
    radius=1
)

surface_points, _ = trimesh.sample.sample_surface(
    mesh,
    1000
)

volume_points = trimesh.sample.volume_mesh(
    mesh,
    1000
)

pd.DataFrame(
    surface_points,
    columns=["x", "y", "z"]
).to_csv("demo_surface_points.csv", index=False)

pd.DataFrame(
    volume_points,
    columns=["x", "y", "z"]
).to_csv("demo_volume_points.csv", index=False)

print("Surface points:", len(surface_points))
print("Volume points:", len(volume_points))
