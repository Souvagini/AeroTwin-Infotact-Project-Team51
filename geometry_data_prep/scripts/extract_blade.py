import trimesh

step_path = (
    "geometry_data_preparation/original/"
    "G1_Model_StardardYaw_forCFD_pitch_0d42.stp"
)

scene = trimesh.load_scene(step_path)

print("AVAILABLE GEOMETRY COMPONENTS")
print("=" * 40)

components = list(scene.geometry.items())

for i, (name, geometry) in enumerate(components):

    print(f"\nComponent Index: {i}")
    print("Name:", name)
    print("Vertices:", len(geometry.vertices))
    print("Faces:", len(geometry.faces))
    print("Bounds:", geometry.bounds)
