"""Skeletonisation, branch graph and compartment assignment."""
import itertools
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

OFFSETS = [o for o in itertools.product((-1, 0, 1), repeat=3) if o != (0, 0, 0)]


def compute_skeleton(mask):
    return skeletonize(np.asarray(mask, dtype=bool), method="lee").astype(bool)


def build_branches(skel, spacing=(1.0, 1.0, 1.0)):
    """26-connected skeleton graph. Nodes are voxels of degree != 2; branches are
    chains of degree-2 voxels between nodes. Loops without nodes are handled."""
    sp = np.asarray(spacing, float)
    coords = [tuple(c) for c in np.argwhere(skel)]
    cset = set(coords)
    nbrs = {c: [tuple(np.add(c, o)) for o in OFFSETS if tuple(np.add(c, o)) in cset] for c in coords}
    deg = {c: len(n) for c, n in nbrs.items()}
    is_node = {c: deg[c] != 2 for c in coords}

    def step(a, b):
        return float(np.linalg.norm((np.asarray(a) - np.asarray(b)) * sp))

    branches, seen_edges, visited = [], set(), set()

    def finish(path):
        steps = [step(path[i], path[i + 1]) for i in range(len(path) - 1)]
        free = int(deg[path[0]] == 1) + int(deg[path[-1]] == 1 and len(path) > 1)
        if deg[path[0]] != 1 and deg[path[-1]] == 1:
            path = path[::-1]
            steps = steps[::-1]
        branches.append({"voxels": np.array(path), "steps": np.array(steps), "free_ends": free,
                         "junction_end": bool(deg[path[-1]] >= 3)})

    for n in sorted(c for c in coords if is_node[c]):
        if not nbrs[n]:
            branches.append({"voxels": np.array([n]), "steps": np.array([]), "free_ends": 0,
                             "junction_end": False})
            continue
        for nb in sorted(nbrs[n]):
            if (n, nb) in seen_edges:
                continue
            path, prev, cur = [n], n, nb
            seen_edges.add((n, nb))
            while True:
                path.append(cur)
                if is_node[cur]:
                    seen_edges.add((cur, prev))
                    break
                visited.add(cur)
                nxt = [x for x in sorted(nbrs[cur]) if x != prev]
                if not nxt:
                    break
                prev, cur = cur, nxt[0]
            finish(path)
    for c in sorted(coords):
        if not is_node[c] and c not in visited:
            path, prev, cur = [c], None, c
            visited.add(c)
            while True:
                cand = [x for x in sorted(nbrs[cur]) if x != prev and x not in visited]
                if not cand:
                    break
                prev, cur = cur, cand[0]
                visited.add(cur)
                path.append(cur)
            path.append(c)
            finish(path)
    return branches


def branch_metrics(branch, edt_um):
    """Length and neck/head radii. Voxels are ordered from the free end (if any);
    the junction end is excluded because it sits inside the parent dendrite."""
    vox = branch["voxels"]
    r = edt_um[tuple(vox.T)]
    inner = r[:-1] if (branch["free_ends"] == 1 and len(r) > 2) else r
    half = max(1, int(np.ceil(len(inner) / 2)))
    head = float(inner[:half].max())
    neck = float(max(inner.min(), 1e-9))
    return {
        "length_um": float(branch["steps"].sum()),
        "neck_radius_um": neck,
        "head_radius_um": head,
        "head_neck_ratio": head / neck,
        "mean_radius_um": float(r.mean()),
        "voxels": vox,
    }


def compartment_masks(mask, skel, voxel_labels):
    """voxel_labels: int array same shape as mask; 1=dendrite skeleton, 2=spine skeleton, 0 elsewhere.
    Every mask voxel takes the label of its nearest skeleton voxel."""
    idx = ndi.distance_transform_edt(~skel, return_indices=True, return_distances=False)
    nearest = voxel_labels[tuple(idx)]
    mask = np.asarray(mask, bool)
    return mask & (nearest == 1), mask & (nearest == 2)
