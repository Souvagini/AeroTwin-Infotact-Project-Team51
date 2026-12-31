import trimesh

mesh = trimesh.creation.icosphere(
    subdivisions=3,
    radius=1
)

print("MESH QUALITY REPORT")
print("-------------------")

print("Vertices:", len(mesh.vertices))
print("Faces:", len(mesh.faces))

print("Watertight:", mesh.is_watertight)
print("Winding consistent:", mesh.is_winding_consistent)
print("Euler number:", mesh.euler_number)

print("Bounds:")
print(mesh.bounds)
