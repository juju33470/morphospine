import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage
from skimage.measure import marching_cubes

from .classify import classify_branches
from .export import write_outputs
from .io import load_mask
from .pipeline import load_params
from .skeleton import branch_metrics, build_branches, compartment_masks, compute_skeleton


def segment(mask, spacing, params):
    vs = params["voxel_size_um"]
    dist = ndimage.distance_transform_edt(mask)
    skel = compute_skeleton(mask)
    branches = build_branches(skel)
    metrics = [branch_metrics(b, dist, vs) for b in branches]
    labels = classify_branches(metrics, params)
    spine_idx = [i for i, lab in enumerate(labels) if lab == "spine"]
    dendrite_mask, spine_mask = compartment_masks(mask, skel, branches, spine_idx)
    return {
        "dendrite_mask": dendrite_mask,
        "spine_mask": spine_mask,
        "branches": branches,
        "metrics": metrics,
        "labels": labels,
        "n_spines": len(spine_idx),
    }


def mesh_of(mask, spacing):
    verts, faces, _, _ = marching_cubes(mask.astype(float), level=0.5, spacing=tuple(spacing))
    return (verts, faces)


def launch_viewer(input_path, outdir, config_path=None):
    import napari
    from magicgui import magicgui

    params = load_params(config_path)
    mask, spacing = load_mask(input_path, params["voxel_size_um"])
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
        summary = write_outputs(
            outdir, mask, spacing, res["dendrite_mask"], res["spine_mask"],
            res["branches"], res["metrics"], res["labels"], state["params"],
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
    Path(args.outdir).mkdir(parents=True, exist_ok=True)
    launch_viewer(args.input, args.outdir, args.config)


if __name__ == "__main__":
    main()
