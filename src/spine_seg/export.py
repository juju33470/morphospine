"""Write all output artefacts."""
import json
import os
import numpy as np
import pandas as pd
from . import io as sio


def export_all(outdir, dendrite_mask, spine_mask, spacing, spine_rows, params):
    os.makedirs(outdir, exist_ok=True)
    sio.save_mask_tif(dendrite_mask, os.path.join(outdir, "dendrite_mask.tif"))
    sio.save_mask_tif(spine_mask, os.path.join(outdir, "spine_mask.tif"))
    for name, m in (("dendrite_surface.stl", dendrite_mask), ("spines_surface.stl", spine_mask)):
        path = os.path.join(outdir, name)
        if sio.mask_to_mesh(m, spacing, path) is None:
            import trimesh
            trimesh.Trimesh().export(path)
    cols = ["length_um", "neck_radius_um", "head_radius_um", "head_neck_ratio", "mean_radius_um", "centroid_um"]
    if params.get("method") == "shaft_first":
        cols = ["length_um", "head_radius_um", "volume_um3", "centroid_um"]
    pd.DataFrame(spine_rows, columns=cols).to_csv(os.path.join(outdir, "spine_metrics.csv"), index=False)
    with open(os.path.join(outdir, "params_snapshot.json"), "w") as f:
        json.dump(params, f, indent=2, sort_keys=True)
    vv = float(np.prod(spacing))
    summary = {
        "n_spines": len(spine_rows),
        "dendrite_volume_um3": float(dendrite_mask.sum() * vv),
        "spine_volume_um3": float(spine_mask.sum() * vv),
    }
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary
