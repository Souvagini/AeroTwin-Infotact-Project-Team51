
# Research on Turbine Blade CAD and Mesh Formats

## 1. Introduction

CAD (Computer-Aided Design) and mesh formats are used to represent three-dimensional engineering objects digitally. In the AeroTwin project, these formats are essential for representing wind turbine blade geometry and extracting spatial coordinates for scientific machine learning.

## 2. CAD Geometry

CAD geometry represents the design and shape of an engineering component using mathematical curves, surfaces and solid representations. It preserves geometric information such as dimensions, curvature and component structure.

## 3. Mesh Representation

A 3D mesh represents an object's geometry using interconnected vertices, edges and faces. A triangular surface mesh consists of vertices connected to form triangular faces, approximating the external surface of an object.

## 4. Common CAD and Mesh Formats

- **STEP (.stp/.step):** Used for exchanging precise engineering CAD geometry between applications.
- **STL (.stl):** Represents 3D surfaces using triangular facets.
- **OBJ (.obj):** Stores 3D vertex coordinates and polygonal face information, commonly used in visualization.
- **PLY (.ply):** Supports 3D point clouds and polygonal meshes, including additional vertex properties.
- **IGES (.igs/.iges):** Used for exchanging engineering curves, surfaces and geometric entities.

## 5. Format Selection for AeroTwin

The project uses the G1 wind turbine CAD model as its reference geometry.

The proposed workflow is:

**STEP → STL → Vertex Extraction → CSV Coordinate Dataset**

STEP will preserve the original CAD geometry, STL will be used for mesh processing, and CSV will store the extracted spatial coordinates.

## 6. Conclusion

Understanding CAD and mesh formats is the first step in preparing turbine blade geometry for scientific machine learning. These formats enable the conversion of engineering geometry into numerical spatial coordinates, which can subsequently be used for PINN training and 3D visualization.
