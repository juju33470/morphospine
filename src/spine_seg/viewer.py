import argparse
import os

import numpy as np
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

from . import io as sio
from .classify import classify_branch
from .export import export_all
from .pipeline import load_params
from .skeleton import branch_metrics, build_branches, compartment_masks, compute_skeleton


def segment(mask, spacing, params):
    mask = np.pad(mask, 2)
    skel = compute_skeleton(mask)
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
            "length_um": m["length_um"],
            "neck_radius_um": m["neck_radius_um"],
            "head_radius_um": m["head_radius_um"],
            "head_neck_ratio": m["head_neck_ratio"],
            "mean_radius_um": m["mean_radius_um"],
            "centroid_um": [round(float(c), 4) for c in cen],
        })
    dend, spine = compartment_masks(mask, skel, labels)
    sl = tuple(slice(2, -2) for _ in range(3))
    return {
        "dendrite_mask": dend[sl],
        "spine_mask": spine[sl],
        "rows": rows,
        "n_spines": len(rows),
        "spacing": spacing,
    }


def mesh_of(mask, spacing):
    verts, faces, _, _ = marching_cubes(np.asarray(mask, float), level=0.5, spacing=tuple(spacing))
    return (verts, faces)


def launch_viewer(input_path, outdir, config_path=None):
    import napari
    from magicgui import magicgui

    params = load_params(config_path)
    mask, spacing = sio.load_mask(input_path, params["voxel_size_um"])
    state = {"params": dict(params)}

    viewer = napari.Viewer(ndisplay=3)
    viewer.add_image(mask, name="raw_surface", colormap="yellow")

    def refresh():
        for name in ["dendrite", "spines"]:
            if name in viewer.layers:
                viewer.layers.remove(name)
        res = segment(mask, spacing, state["params"])
        viewer.add_surface(mesh_of(res["dendrite_mask"], spacing), name="dendrite", colormap="yellow")
        viewer.add_surface(mesh_of(res["spine_mask"], spacing), name="spines", colormap="magenta")
        viewer.status = f"{res['n_spines']} spines detected"

    @magicgui(
        spine_max_length_um={"widget_type": "FloatSlider", "min": 0.5, "max": 8.0, "step": 0.1, "value": params["spine_max_length_um"]},
        spine_min_head_radius_um={"widget_type": "FloatSlider", "min": 0.05, "max": 1.0, "step": 0.01, "value": params["spine_min_head_radius_um"]},
        spine_head_neck_ratio={"widget_type": "FloatSlider", "min": 1.0, "max": 4.0, "step": 0.05, "value": params["spine_head_neck_ratio"]},
        min_branch_length_um={"widget_type": "FloatSlider", "min": 0.05, "max": 2.0, "step": 0.05, "value": params["min_branch_length_um"]},
        auto_call=True,
    )
    def tune(spine_max_length_um, spine_min_head_radius_um, spine_head_neck_ratio, min_branch_length_um):
        state["params"].update(
            spine_max_length_um=spine_max_length_um,
            spine_min_head_radius_um=spine_min_head_radius_um,
            spine_head_neck_ratio=spine_head_neck_ratio,
            min_branch_length_um=min_branch_length_um,
        )
        refresh()

    @magicgui(call_button="Export results (TIF masks + STL surfaces + metrics)")
    def export():
        res = segment(mask, spacing, state["params"])
        summary = export_all(
            outdir, res["dendrite_mask"], res["spine_mask"], res["spacing"], res["rows"], state["params"]
        )
        viewer.status = f"Exported to {outdir}: {summary['n_spines']} spines"

    viewer.window.add_dock_widget(tune)
    viewer.window.add_dock_widget(export)
    refresh()
    napari.run()


def main(argv=None):
    parser = argparse.ArgumentParser(prog="morphospine-view", description="Interactive 3D viewer for threshold tuning")
    parser.add_argument("--input", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--config", default=None)
    args = parser.parse_args(argv)
    os.makedirs(args.outdir, exist_ok=True)
    launch_viewer(args.input, args.outdir, args.config)


if __name__ == "__main__":
    main()
