# Spatial Boundaries of 3D Geometry

## 1. What is a Bounding Box?
A bounding box is the smallest axis-aligned 3D box that contains all the vertices of a mesh.

## 2. Minimum and Maximum Coordinates
A bounding box has six boundary values:

- X_min and X_max
- Y_min and Y_max
- Z_min and Z_max

These values define the spatial extent of the geometry.

## 3. Calculating Spatial Boundaries
Using Python and Trimesh:

```python
bounds = mesh.bounds

minimum = bounds[0]
maximum = bounds[1]

print("Minimum XYZ:", minimum)
print("Maximum XYZ:", maximum)
```

## 4. Why Are Spatial Boundaries Important in AeroTwin?
AeroTwin uses spatial coordinates (x, y, z) as inputs to its temperature prediction model.

Knowing the geometry's boundaries helps us:
- Define the 3D spatial domain.
- Set coordinate limits for collocation-point generation.
- Understand the overall dimensions of the turbine blade.

## 5. Bounding Box vs Actual Geometry
A bounding box may contain empty space because turbine blades have complex shapes.

Therefore, a point inside the bounding box is not necessarily inside the blade.

We must validate sampled points against the actual geometry before treating them as valid interior points.

## 6. Current Status
The examples used during this lesson are demonstrations. The actual G1 turbine blade boundaries will be recorded after inspecting the selected blade component from the STEP file.
