
import trimesh
from pathlib import Path

step_path = Path(
    "geometry_data_preparation/original/"
    "G1_Model_StardardYaw_forCFD_pitch_0d42.stp"
)

if not step_path.exists():
    raise FileNotFoundError(
        f"STEP file not found: {step_path}"
    )

print("Loading G1 turbine geometry...")

scene = trimesh.load_scene(step_path)

print("\nGEOMETRY INSPECTION")
print("-------------------")

print("Scene type:", type(scene))
print("Number of components:", len(scene.geometry))

for name, geometry in scene.geometry.items():

    print("\nComponent:", name)
    print("Vertices:", len(geometry.vertices))
    print("Faces:", len(geometry.faces))
    print("Bounds:")
    print(geometry.bounds)

print("\nSTEP geometry inspection completed.")
