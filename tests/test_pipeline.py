import json
import os

import numpy as np
import pytest

trimesh = pytest.importorskip("trimesh")

from spine_seg.pipeline import run  # noqa: E402


def synthetic_dendrite():
    parts = [trimesh.creation.cylinder(radius=0.5, height=10, sections=48)]
    for i, z in enumerate([-3.5, -1.8, 0.0, 1.8, 3.5]):
        a = 2 * np.pi * i / 5
        d = np.array([np.cos(a), np.sin(a), 0.0])
        neck_len = 1.3
        neck = trimesh.creation.cylinder(radius=0.15, height=neck_len, sections=16)
        z_axis = np.array([0.0, 0.0, 1.0])
        T = trimesh.geometry.align_vectors(z_axis, d)
        T[:3, 3] = d * neck_len / 2 + np.array([0, 0, z])
        neck.apply_transform(T)
        head = trimesh.creation.icosphere(subdivisions=3, radius=0.4)
        head.apply_translation(d * neck_len + np.array([0, 0, z]))
        parts += [neck, head]
    return trimesh.boolean.union(parts, engine="manifold")


def test_end_to_end(tmp_path):
    inp = tmp_path / "dendrite.stl"
    synthetic_dendrite().export(inp)
    out = tmp_path / "out"
    summary = run(str(inp), str(out), None, 0.1)
    assert 3 <= summary["n_spines"] <= 7
    for name in ["dendrite_mask.tif", "spine_mask.tif", "dendrite_surface.stl",
                 "spines_surface.stl", "spine_metrics.csv", "params_snapshot.json", "summary.json"]:
        assert os.path.exists(out / name)
    assert json.load(open(out / "summary.json"))["n_spines"] == summary["n_spines"]
