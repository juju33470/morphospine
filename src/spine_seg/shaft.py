"""Shaft-first segmentation: rebuild the dendritic shaft, spines are what remains."""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from .skeleton import build_branches

CUBE = np.ones((3, 3, 3))


def shaft_axis(skel, edt, spacing, max_spur_um, min_axis_um, rounds=3):
    """Prune short terminal branches and drop small fragments."""
    core = skel.copy()
    for _ in range(rounds):
        for b in build_branches(core, spacing):
            r = edt[tuple(b["voxels"].T)]
            # a spur as thick as its parent is the end of a dendrite, not a spine
            if b["free_ends"] == 1 and b["steps"].sum() <= max_spur_um and np.median(r) < 0.8 * r[-1]:
                core[tuple(b["voxels"][:-1].T)] = False
    lab, _ = ndi.label(core, CUBE)
    size = np.bincount(lab.ravel())
    return core & (size[lab] * min(spacing) >= min_axis_um)


def segment(mask, skel, spacing, p):
    """Return (dendrite_mask, spine_mask, spine_rows without centroid offset)."""
    edt = ndi.distance_transform_edt(mask, sampling=spacing)
    core = shaft_axis(skel, edt, spacing, p["spine_max_length_um"], p["shaft_min_axis_um"])
    spine = np.zeros(mask.shape, bool)
    if not core.any():
        return mask.copy(), spine, []
    pts = np.argwhere(core)
    tree = cKDTree(pts * spacing)
    _, nb = tree.query(pts * spacing, k=min(25, len(pts)))
    radius = np.zeros(mask.shape, np.float32)
    radius[core] = np.median(edt[core][nb.reshape(len(pts), -1)], axis=1)
    dist, idx = ndi.distance_transform_edt(~core, sampling=spacing, return_indices=True)
    excess = dist - radius[tuple(idx)]
    lab, _ = ndi.label(mask & (excess > p["shaft_margin_um"]), CUBE)
    voxel = float(np.prod(spacing))
    rows = []
    for i, sl in enumerate(ndi.find_objects(lab), 1):
        comp = lab[sl] == i
        volume = comp.sum() * voxel
        if not p["spine_min_volume_um3"] <= volume <= p["spine_max_volume_um3"]:
            continue
        spine[sl] |= comp
        cen = np.argwhere(comp).mean(axis=0) + [s.start for s in sl]
        rows.append({"length_um": float(excess[sl][comp].max()),
                     "head_radius_um": float(edt[sl][comp].max()),
                     "volume_um3": float(volume), "centroid_vox": cen})
    return mask & ~spine, spine, rows
