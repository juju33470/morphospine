"""End-to-end pipeline and CLI."""
import argparse
import os
import numpy as np
import yaml
from scipy import ndimage as ndi
from . import io as sio
from . import shaft
from .classify import classify_branch
from .export import export_all
from .skeleton import branch_metrics, build_branches, compartment_masks, compute_skeleton

DEFAULT_CONFIG = os.path.join(os.path.dirname(__file__), "..", "..", "config", "default_params.yaml")
DEFAULTS = {
    "voxel_size_um": 0.1, "smooth_iterations": 2, "smooth_lambda": 0.5,
    "spine_max_length_um": 3.0, "spine_min_head_radius_um": 0.25,
    "spine_head_neck_ratio": 1.3, "min_branch_length_um": 0.2,
    "method": "branches", "shaft_margin_um": 0.3, "shaft_min_axis_um": 5.0,
    "spine_min_volume_um3": 0.03, "spine_max_volume_um3": 6.0,
}


def load_params(config_path=None, voxel_size=None):
    params = dict(DEFAULTS)
    path = config_path or DEFAULT_CONFIG
    if os.path.exists(path):
        with open(path) as f:
            params.update(yaml.safe_load(f) or {})
    if voxel_size is not None:
        params["voxel_size_um"] = float(voxel_size)
    return params


def run(input_path, outdir, config_path=None, voxel_size=None):
    params = load_params(config_path, voxel_size)
    mask, spacing = sio.load_mask(
        input_path, params["voxel_size_um"],
        smooth_iterations=params.get("smooth_iterations", 0),
        smooth_lambda=params.get("smooth_lambda", 0.5),
    )
    mask = np.pad(mask, 2)
    skel = compute_skeleton(mask)
    sl = tuple(slice(2, -2) for _ in range(3))
    if params["method"] == "shaft_first":
        dend, spine, rows = shaft.segment(mask, skel, spacing, params)
        for row in rows:
            cen = (row.pop("centroid_vox") - 2) * np.asarray(spacing)
            row["centroid_um"] = [round(float(c), 4) for c in cen]
        return export_all(outdir, dend[sl], spine[sl], spacing, rows, params)
    edt = ndi.distance_transform_edt(mask, sampling=spacing)
    branches = build_branches(skel, spacing)
    labels = np.zeros(mask.shape, np.uint8)
    for b in branches:
        labels[tuple(b["voxels"].T)] = 1
    rows = []
    for b in branches:
        m = branch_metrics(b, edt)
        if classify_branch(b["free_ends"], m, params) != "spine":
            continue
        vox = m["voxels"]
        keep = vox[:-1] if (b["junction_end"] and len(vox) > 1) else vox
        labels[tuple(keep.T)] = 2
        cen = (vox.mean(axis=0) - 2) * np.asarray(spacing)
        rows.append({
            "length_um": m["length_um"], "neck_radius_um": m["neck_radius_um"],
            "head_radius_um": m["head_radius_um"], "head_neck_ratio": m["head_neck_ratio"],
            "mean_radius_um": m["mean_radius_um"],
            "centroid_um": [round(float(c), 4) for c in cen],
        })
    dend, spine = compartment_masks(mask, skel, labels)
    return export_all(outdir, dend[sl], spine[sl], spacing, rows, params)


def main(argv=None):
    p = argparse.ArgumentParser(prog="morphospine", description="Segment dendrites and spines.")
    p.add_argument("--input", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--config", default=None)
    p.add_argument("--voxel-size", type=float, default=None)
    a = p.parse_args(argv)
    s = run(a.input, a.outdir, a.config, a.voxel_size)
    print(s)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
