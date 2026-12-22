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


def validate(mesh, pts, accept_rate):
    """Checks that do not trust the sampler: they test the finished points directly."""
    lo, hi = mesh.bounds
    bbox_vol = float(np.prod(hi - lo))
    n = len(pts)
    mc_volume = bbox_vol * accept_rate
    # standard error of a hit-rate estimate from `tried` samples is roughly sqrt(p(1-p)/tried);
    # with `n` hits that is about  vol * sqrt((1-p)/n)  -> use 4 sigma as the tolerance
    tol = 4 * np.sqrt((1 - accept_rate) / n)
    rel_err = abs(mc_volume - mesh.volume) / mesh.volume
    thirds = np.histogram(pts[:, 1], bins=3, range=(lo[1], hi[1]))[0] / n
    return {
        "n_points": int(n),
        "all_finite": bool(np.isfinite(pts).all()),
        "all_inside_mesh": bool(contains_chunked(mesh, pts).all()),
        "all_inside_bbox": bool(((pts >= lo) & (pts <= hi)).all()),
        "duplicates": int(n - len(np.unique(np.round(pts, 9), axis=0))),
        "mesh_watertight": bool(mesh.is_watertight),
        "mesh_volume": float(mesh.volume),
        "monte_carlo_volume": float(mc_volume),
        "volume_rel_error": float(rel_err),
        "volume_tolerance_4sigma": float(tol),
        "volume_check_passed": bool(rel_err <= tol),
        "share_of_points_by_span_third_root_mid_tip": [round(float(s), 4) for s in thirds],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mesh", default="data/blade.obj", help="closed blade mesh (.obj or .glb)")
    ap.add_argument("--n", type=int, default=10000, help="number of collocation points")
    ap.add_argument("--seed", type=int, default=0, help="random seed (same seed = same points)")
    ap.add_argument("--out-dir", default="data")
    args = ap.parse_args()

    # process=False keeps the mesh exactly as it is in the file (no merging or reordering)
    mesh = trimesh.load(args.mesh, force="mesh", process=False)
    if not mesh.is_watertight:
        sys.exit("ERROR: mesh is not watertight, so 'inside' is not well defined. "
                 "Fix the mesh (holes) before generating points.")

    rng = np.random.default_rng(args.seed)
    pts, accept_rate, tried = sample_inside(mesh, args.n, rng)

    bmin, bmax = mesh.bounds
    L_ref = float((bmax - bmin).max())
    norm = (pts - bmin) / L_ref

    checks = validate(mesh, pts, accept_rate)


def validate(mesh, pts, accept_rate):
    """Checks that do not trust the sampler: they test the finished points directly."""
    lo, hi = mesh.bounds
    bbox_vol = float(np.prod(hi - lo))
    n = len(pts)
    mc_volume = bbox_vol * accept_rate
    # standard error of a hit-rate estimate from `tried` samples is roughly sqrt(p(1-p)/tried);
    # with `n` hits that is about  vol * sqrt((1-p)/n)  -> use 4 sigma as the tolerance
    tol = 4 * np.sqrt((1 - accept_rate) / n)
    rel_err = abs(mc_volume - mesh.volume) / mesh.volume
    thirds = np.histogram(pts[:, 1], bins=3, range=(lo[1], hi[1]))[0] / n
    return {
        "n_points": int(n),
        "all_finite": bool(np.isfinite(pts).all()),
        "all_inside_mesh": bool(contains_chunked(mesh, pts).all()),
        "all_inside_bbox": bool(((pts >= lo) & (pts <= hi)).all()),
        "duplicates": int(n - len(np.unique(np.round(pts, 9), axis=0))),
        "mesh_watertight": bool(mesh.is_watertight),
        "mesh_volume": float(mesh.volume),
        "monte_carlo_volume": float(mc_volume),
        "volume_rel_error": float(rel_err),
        "volume_tolerance_4sigma": float(tol),
        "volume_check_passed": bool(rel_err <= tol),
        "share_of_points_by_span_third_root_mid_tip": [round(float(s), 4) for s in thirds],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mesh", default="data/blade.obj", help="closed blade mesh (.obj or .glb)")
    ap.add_argument("--n", type=int, default=10000, help="number of collocation points")
    ap.add_argument("--seed", type=int, default=0, help="random seed (same seed = same points)")
    ap.add_argument("--out-dir", default="data")
    args = ap.parse_args()

    # process=False keeps the mesh exactly as it is in the file (no merging or reordering)
    mesh = trimesh.load(args.mesh, force="mesh", process=False)
    if not mesh.is_watertight:
        sys.exit("ERROR: mesh is not watertight, so 'inside' is not well defined. "
                 "Fix the mesh (holes) before generating points.")

    rng = np.random.default_rng(args.seed)
    pts, accept_rate, tried = sample_inside(mesh, args.n, rng)

    bmin, bmax = mesh.bounds
    L_ref = float((bmax - bmin).max())
    norm = (pts - bmin) / L_ref

    checks = validate(mesh, pts, accept_rate)