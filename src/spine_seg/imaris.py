"""Read image/surface inputs tied to an .ims file and write the two classes back as channels."""
import os
import re
import shutil

import h5py
import numpy as np
import trimesh
from scipy import ndimage as ndi

from . import shaft
from .skeleton import compute_skeleton


def _text(attr):
    return b"".join(attr).decode(errors="replace")


def _attr(value):
    return np.frombuffer(str(value).encode(), dtype="S1")


def geometry(path):
    """(shape zyx, voxel size zyx in um, origin zyx in um)."""
    with h5py.File(path, "r") as f:
        a = f["DataSetInfo/Image"].attrs
        shape = np.array([int(_text(a[k])) for k in "ZYX"])
        lo = np.array([float(_text(a[f"ExtMin{i}"])) for i in (2, 1, 0)])
        hi = np.array([float(_text(a[f"ExtMax{i}"])) for i in (2, 1, 0)])
    return shape, (hi - lo) / shape, lo


def read_channel(path, channel):
    shape = geometry(path)[0]
    with h5py.File(path, "r") as f:
        d = f[f"DataSet/ResolutionLevel 0/TimePoint 0/Channel {channel}/Data"]
        return d[: shape[0], : shape[1], : shape[2]]


def load_mesh(path):
    if os.path.splitext(path)[1].lower() != ".wrl":
        return trimesh.load(path, force="mesh")
    # minimal VRML reader: IndexedFaceSet point/coordIndex blocks, no node transforms
    text = open(path, errors="replace").read()
    points = re.findall(r"\bpoint\s*\[([^\]]*)\]", text)
    indices = re.findall(r"\bcoordIndex\s*\[([^\]]*)\]", text)
    meshes = []
    for p, i in zip(points, indices):
        v = np.array(p.replace(",", " ").split(), float).reshape(-1, 3)
        faces, poly = [], []
        for n in map(int, i.replace(",", " ").split()):
            if n >= 0:
                poly.append(n)
                continue
            faces += [(poly[0], a, b) for a, b in zip(poly[1:], poly[2:])]
            poly = []
        meshes.append(trimesh.Trimesh(v, faces, process=False))
    if not meshes:
        raise ValueError("no IndexedFaceSet found in VRML file")
    return trimesh.util.concatenate(meshes)


def mask_from_mesh(path, ims, pitch):
    """Voxelize in physical coordinates. Returns (mask zyx, origin zyx um)."""
    mesh = load_mesh(path)
    shape, size, lo = geometry(ims)
    hi = lo + shape * size
    bmin, bmax = mesh.bounds[:, ::-1]
    if np.any(bmin < lo - 1) or np.any(bmax > hi + 1):
        raise ValueError(f"mesh bounds {bmin}..{bmax} (zyx) fall outside image {lo}..{hi}: check units/origin")
    vox = mesh.voxelized(pitch).fill()
    return np.asarray(vox.matrix, bool).transpose(2, 1, 0), vox.transform[:3, 3][::-1]


def mask_from_channel(ims, channel, pitch):
    """Binary mask from a channel (Imaris: Surface > Mask All), resampled to isotropic voxels."""
    data = read_channel(ims, channel) > 0
    _, size, lo = geometry(ims)
    zz = np.nonzero(data)
    if not len(zz[0]):
        raise ValueError(f"channel {channel} is empty")
    a = np.array([v.min() for v in zz])
    b = np.array([v.max() + 1 for v in zz])
    crop = data[tuple(slice(i, j) for i, j in zip(a, b))]
    return ndi.zoom(crop.astype(np.uint8), size / pitch, order=0, grid_mode=True, mode="grid-constant") > 0, \
        lo + a * size + pitch / 2


def segment(mask, pitch, params):
    spacing = (pitch,) * 3
    padded = np.pad(mask, 2)
    dend, spine, rows = shaft.segment(padded, compute_skeleton(padded), spacing, params)
    cut = (slice(2, -2),) * 3
    return dend[cut], spine[cut], rows


def write_ims(src, out, masks, origin, pitch):
    """Copy src and append one 0/255 channel per (name, rgb, mask) at every resolution level."""
    if os.path.abspath(src) == os.path.abspath(out):
        raise ValueError("output must differ from the input file")
    shape, size, lo = geometry(src)
    shutil.copyfile(src, out)
    with h5py.File(out, "r+") as f:
        first = len([k for k in f["DataSet/ResolutionLevel 0/TimePoint 0"] if k.startswith("Channel")])
        for n, (name, color, mask) in enumerate(masks):
            channel = f"Channel {first + n}"
            for level in f["DataSet"]:
                for time in f["DataSet"][level]:
                    ref = f[f"DataSet/{level}/{time}/Channel 0"]
                    stored = ref["Data"].shape
                    real = [int(_text(ref.attrs[f"ImageSize{k}"])) for k in "ZYX"]
                    z, y, x = [np.round((lo[i] + (np.arange(real[i]) + .5) * shape[i] * size[i] / real[i]
                                         - origin[i]) / pitch).astype(int) for i in range(3)]
                    data = np.zeros(stored, ref["Data"].dtype)
                    oy = (y >= 0) & (y < mask.shape[1])
                    ox = (x >= 0) & (x < mask.shape[2])
                    for k, zi in enumerate(z):
                        if 0 <= zi < mask.shape[0]:
                            data[k][np.ix_(np.where(oy)[0], np.where(ox)[0])] = mask[zi][np.ix_(y[oy], x[ox])] * 255
                    g = f[f"DataSet/{level}/{time}"].create_group(channel)
                    g.create_dataset("Data", data=data, chunks=ref["Data"].chunks, compression="gzip")
                    for key, value in ref.attrs.items():
                        g.attrs[key] = value
                    g.attrs["HistogramMin"] = _attr("0.000")
                    g.attrs["HistogramMax"] = _attr("255.000")
                    g.create_dataset("Histogram", data=np.bincount((data[:real[0], :real[1], :real[2]] > 0).ravel() * 255,
                                                                   minlength=256).astype(np.uint64))
            info = f["DataSetInfo"].create_group(channel)
            for key, value in (("Name", name), ("Color", " ".join(f"{c:.3f}" for c in color)),
                               ("ColorMode", "BaseColor"), ("ColorOpacity", "1.000"), ("ColorRange", "0 255")):
                info.attrs[key] = _attr(value)
        a = f["DataSetInfo/Image"].attrs
        if "C" in a:
            a["C"] = _attr(first + len(masks))
