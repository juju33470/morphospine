"""MorphoSpine: surface (or mask channel) + .ims -> two-class .ims, with a napari preview."""
import argparse

import pandas as pd

from . import imaris
from .pipeline import load_params

SLIDERS = {"shaft_margin_um": (0.0, 1.0), "spine_max_length_um": (0.5, 8.0),
           "spine_min_volume_um3": (0.0, 1.0), "spine_max_volume_um3": (1.0, 30.0)}


def export(args, dend, spine, rows, origin, params):
    imaris.write_ims(args.ims, args.out, [("Dendrite", (0, .5, 1), dend), ("Spine", (1, .2, 0), spine)],
                     origin, args.pitch)
    for r in rows:
        z, y, x = origin + r.pop("centroid_vox") * args.pitch
        r["centroid_um"] = [round(float(v), 3) for v in (x, y, z)]
    pd.DataFrame(rows).to_csv(args.out.rsplit(".", 1)[0] + "_spines.csv", index=False)
    print(f"{len(rows)} spines -> {args.out}")


def gui(args, mask, origin, params):
    import napari
    import numpy as np
    from magicgui import magicgui

    _, size, lo = imaris.geometry(args.ims)
    viewer = napari.Viewer(ndisplay=3)
    viewer.add_image(imaris.read_channel(args.ims, args.channel), scale=size, translate=lo + size / 2, name="image")
    labels = viewer.add_labels(mask.astype(np.uint8), scale=(args.pitch,) * 3, translate=origin, name="classes")
    state = {}

    def run(**values):
        params.update(values)
        dend, spine, rows = imaris.segment(mask, args.pitch, params)
        labels.data = dend.astype(np.uint8) + 2 * spine.astype(np.uint8)
        state["result"] = (dend, spine, rows)
        viewer.status = f"{len(rows)} spines"

    def preview(shaft_margin_um: float, spine_max_length_um: float,
                spine_min_volume_um3: float, spine_max_volume_um3: float):
        run(shaft_margin_um=shaft_margin_um, spine_max_length_um=spine_max_length_um,
            spine_min_volume_um3=spine_min_volume_um3, spine_max_volume_um3=spine_max_volume_um3)

    def save():
        if "result" in state:
            dend, spine, rows = state["result"]
            export(args, dend, spine, [dict(r) for r in rows], origin, params)
            viewer.status = f"saved {args.out}"

    options = {k: {"widget_type": "FloatSlider", "min": a, "max": b, "value": params[k]}
               for k, (a, b) in SLIDERS.items()}
    viewer.window.add_dock_widget(magicgui(preview, call_button="Segmenter", **options))
    viewer.window.add_dock_widget(magicgui(save, call_button="Exporter en .ims"))
    napari.run()


def main(argv=None):
    p = argparse.ArgumentParser(prog="morphospine-ims", description=__doc__)
    p.add_argument("--ims", required=True)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--surface", help="STL/PLY/OBJ/WRL in the image's um coordinates")
    source.add_argument("--mask-channel", type=int, help="0-based channel holding the masked surface")
    p.add_argument("--out", required=True)
    p.add_argument("--channel", type=int, default=0, help="image channel shown in napari")
    p.add_argument("--pitch", type=float, default=0.2)
    p.add_argument("--config")
    p.add_argument("--no-gui", action="store_true")
    args = p.parse_args(argv)
    params = load_params(args.config)
    if args.surface:
        mask, origin = imaris.mask_from_mesh(args.surface, args.ims, args.pitch)
    else:
        mask, origin = imaris.mask_from_channel(args.ims, args.mask_channel, args.pitch)
    if args.no_gui:
        dend, spine, rows = imaris.segment(mask, args.pitch, params)
        export(args, dend, spine, rows, origin, params)
    else:
        gui(args, mask, origin, params)


if __name__ == "__main__":
    main()
