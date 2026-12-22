"""
AeroTwin Week 2 (Collins): generate random spatial collocation points inside the turbine blade.

A collocation point is a spot (x, y, z) inside the blade where the PINN is asked to obey the heat
equation. The PINN adds a time t to each point during training, so this file only deals with space.

How the points are made (rejection sampling):
  1. Take the blade mesh and find its bounding box (the smallest box around it).
  2. Throw random points uniformly into that box.
  3. Keep only the points that are INSIDE the mesh. Throw the rest away.
  4. Repeat until we have N points.
Because the points are uniform in the box and we only filter, the kept points are uniform in the
blade's volume. (If we instead squeezed a box into a blade shape, the thin tip would get too many.)

Outputs (in --out-dir):
  collocation_points.csv               index,x,y,z,xn,yn,zn   (x,y,z = mesh units, xn,yn,zn = normalised)
  collocation_points_normalized.npy    float32 array (N, 3): the xn,yn,zn columns, ready for PyTorch
  collocation_meta.json                seed, N, bounding box, L_ref, normalisation formula, check results

Normalisation:  xn = (x - bbox_min) / L_ref   with ONE L_ref (the longest side) for x, y and z.
One shared scale matters: scaling axes differently would change the Laplacian in the heat equation.

Usage:
  python generate_collocation_points.py --mesh data/blade.obj --n 10000 --seed 0 --out-dir data
"""

import json
import sys
from pathlib import Path

import numpy as np
import trimesh


CHUNK = 4000  # points tested against the mesh at once (bigger chunks can run out of memory)


def contains_chunked(mesh, pts):
    """mesh.contains() in small pieces, so memory use stays small however many points we test."""
    return np.concatenate([mesh.contains(pts[i:i + CHUNK]) for i in range(0, len(pts), CHUNK)])


def sample_inside(mesh, n, rng):
    """Rejection sampling: uniform random points in the bbox, keep those inside the mesh.

    Every random point we draw is tested, so `tried` counts all of them and `have / tried` is an
    honest estimate of (blade volume / bbox volume). We stop as soon as we have at least n kept
    points, then use exactly the first n of them.
    """
    lo, hi = mesh.bounds
    kept, tried, have = [], 0, 0
    while have < n:
        pts = rng.uniform(lo, hi, size=(CHUNK, 3))
        ok = mesh.contains(pts)
        tried += CHUNK
        kept.append(pts[ok])
        have += int(ok.sum())
    pts = np.concatenate(kept)[:n]
    return pts, have / tried, tried