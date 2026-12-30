"""Mesh smoothing and discrete curvature."""
import numpy as np


def smooth_mesh(mesh, iterations=2, lamb=0.5):
    import trimesh
    out = mesh.copy()
    trimesh.smoothing.filter_laplacian(out, lamb=lamb, iterations=int(iterations))
    return out


def vertex_curvatures(mesh, radius=None):
    """Per-vertex discrete Gaussian and mean curvature (measures normalised by local area)."""
    from trimesh import curvature
    if radius is None:
        radius = float(mesh.edges_unique_length.mean()) * 2.0
    pts = mesh.vertices
    gauss = curvature.discrete_gaussian_curvature_measure(mesh, pts, radius)
    mean = curvature.discrete_mean_curvature_measure(mesh, pts, radius)
    area = np.pi * radius ** 2
    return gauss / area, mean / area
