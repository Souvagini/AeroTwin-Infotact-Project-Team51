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

scene = trimesh.load_scene(step_path)

print("G1 TURBINE GEOMETRY INSPECTION")
print("=" * 45)

print("Number of geometry objects:", len(scene.geometry))

for index, (name, geometry) in enumerate(
    scene.geometry.items()
):
    print(f"\nComponent {index}")
    print("Name:", name)
    print("Vertices:", len(geometry.vertices))
    print("Faces:", len(geometry.faces))
    print("Bounds:")
    print(geometry.bounds)
