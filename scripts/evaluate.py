"""Compare spine_metrics.csv centroids with the spines of an Imaris Filament (.ims)."""
import argparse
import ast

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def reference_spines(ims, path):
    with h5py.File(ims, "r") as f:
        g = f[path]
        v = g["Vertex"][:]
        xyz = np.c_[v["PositionX"], v["PositionY"], v["PositionZ"]].astype(float)
        idx = g["SpineVertex"]["IndexVertex"][:]
        return [xyz[idx[s["IndexSpineVertexBegin"]:s["IndexSpineVertexEnd"]]] for s in g["Spine"][:]]


def densify(p):
    t = np.linspace(0, 1, 10)[:, None]
    return np.vstack([p] + [a + (b - a) * t for a, b in zip(p[:-1], p[1:])])


def match(spines, centroids, tol=1.0):
    """Greedy one-to-one matching, closest pairs first."""
    if not spines or not len(centroids):
        return 0
    d = np.array([cKDTree(densify(s)).query(centroids)[0] for s in spines])
    ref, det = set(), set()
    for _, i, j in sorted((d[i, j], i, j) for i, j in zip(*np.where(d < tol))):
        if i not in ref and j not in det:
            ref.add(i)
            det.add(j)
    return len(ref)


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--ims", required=True)
    a.add_argument("--csv", required=True, help="from a TIFF input (centroids in z, y, x order)")
    a.add_argument("--origin", type=float, nargs=3, default=[0, 0, 0], help="crop origin z y x (um)")
    a.add_argument("--size", type=float, nargs=3, required=True, help="crop size z y x (um)")
    a.add_argument("--filament", default="Workflows/Workflow0/Step0/Scene8/Content/Filaments0")
    args = a.parse_args()
    lo = np.array(args.origin[::-1])
    hi = lo + args.size[::-1]
    inside = lambda p: np.all((p > lo + 1) & (p < hi - 1))
    det = pd.read_csv(args.csv)
    c = np.array([ast.literal_eval(x) for x in det.centroid_um]).reshape(-1, 3)[:, ::-1] + lo
    c = c[[inside(x) for x in c]]
    ref = [s for s in reference_spines(args.ims, args.filament) if inside(s.mean(axis=0))]
    n = match(ref, c)
    print(f"reference={len(ref)} detected={len(c)} matched={n} "
          f"recall={n / max(len(ref), 1):.2f} precision={n / max(len(c), 1):.2f}")


if __name__ == "__main__":
    main()
