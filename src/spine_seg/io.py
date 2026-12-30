"""Input/output helpers: masks (TIFF) and meshes (STL/VTK/PLY/OBJ)."""
import os
import numpy as np

MESH_EXT = (".stl", ".vtk", ".ply", ".obj")
TIF_EXT = (".tif", ".tiff")


def load_mask(path, voxel_size_um, smooth_iterations=0, smooth_lambda=0.5):
    """Load a binary mask. Returns (mask[bool], spacing tuple in um)."""
    ext = os.path.splitext(str(path))[1].lower()
    spacing = (float(voxel_size_um),) * 3
    if ext in TIF_EXT:
        import tifffile
        mask = np.asarray(tifffile.imread(path)) > 0
        return mask, spacing
    if ext in MESH_EXT:
        import trimesh
        from .mesh_ops import smooth_mesh
        mesh = trimesh.load(path, force="mesh")
        if smooth_iterations > 0:
            mesh = smooth_mesh(mesh, smooth_iterations, smooth_lambda)
        vox = mesh.voxelized(float(voxel_size_um)).fill()
        return np.asarray(vox.matrix, dtype=bool), spacing
    raise ValueError(f"Unsupported input format: {ext}")


def save_mask_tif(mask, path):
    import tifffile
    tifffile.imwrite(path, (np.asarray(mask) > 0).astype(np.uint8) * 255)


def mask_to_mesh(mask, spacing, path):
    """Marching cubes on a binary mask, exported as STL. Returns the trimesh (or None if empty)."""
    import trimesh
    from skimage import measure
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return None
    padded = np.pad(mask, 1).astype(np.float32)
    verts, faces, _, _ = measure.marching_cubes(padded, level=0.5, spacing=spacing)
    verts = verts - np.asarray(spacing)
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    mesh.export(path)
    return mesh
