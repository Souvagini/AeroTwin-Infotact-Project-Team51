import trimesh
from pathlib import Path

mesh = trimesh.creation.icosphere(
    subdivisions=3,
    radius=1
)

output_dir = Path("geometry_data_preparation/exports")
output_dir.mkdir(parents=True, exist_ok=True)

glb_path = output_dir / "demo_geometry.glb"
mesh.export(glb_path)

stl_path = output_dir / "demo_geometry.stl"
mesh.export(stl_path)

print("Export completed!")
print("GLB:", glb_path)
print("STL:", stl_path)
