import numpy as np

from spine_seg.shaft import segment
from spine_seg.skeleton import compute_skeleton


def test_shaft_first_finds_short_spines():
    h = 0.1
    z, y, x = np.indices((40, 60, 140)) * h
    mask = ((z - 2) ** 2 + (y - 2) ** 2 <= 0.5 ** 2) & (x > 1) & (x < 13)
    for cx in (3, 5, 7, 9, 11):
        mask |= ((x - cx) ** 2 + (z - 2) ** 2 <= 0.15 ** 2) & (y >= 2) & (y <= 3.3)
        mask |= (x - cx) ** 2 + (y - 3.3) ** 2 + (z - 2) ** 2 <= 0.3 ** 2
    p = {"spine_max_length_um": 3.0, "shaft_min_axis_um": 5.0, "shaft_margin_um": 0.3,
         "spine_min_volume_um3": 0.03, "spine_max_volume_um3": 6.0}
    dend, spine, rows = segment(mask, compute_skeleton(mask), (h,) * 3, p)
    assert len(rows) == 5
    assert not (dend & spine).any()
    assert ((dend | spine) == mask).all()
