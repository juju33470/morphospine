# MorphoSpine

Reproducible geometric segmentation of dendrites versus dendritic spines from an Imaris surface export. No learning step: the result depends only on the input and a versioned YAML parameter file.

## Principle

1. Load a binary mask (TIFF) or a surface mesh (STL/VTK/PLY/OBJ, voxelized at the chosen pitch and filled).
2. Skeletonize in 3D (Lee thinning) and build the 26-connected skeleton graph (nodes = voxels of degree != 2).
3. For each branch, measure length and neck/head radii from the Euclidean distance transform.
4. Label a branch as spine if it has a free end, a length within [`min_branch_length_um`, `spine_max_length_um`], a head radius >= `spine_min_head_radius_um` and a head/neck ratio >= `spine_head_neck_ratio`; otherwise dendrite.
5. Assign every mask voxel to its nearest skeleton voxel to obtain the dendrite and spine masks, then export masks, surfaces and metrics.

## Installation

Python 3.12 requis. Environnement reproductible figé (recommandé) :

```bash
conda env create -f environment.yml   # ou : python3.12 -m venv .venv
pip install -r requirements-lock.txt
pip install -e .[test]                # +[gui] pour l'interface visuelle
```

## Usage

```bash
morphospine --input dendrite.stl --outdir results --config config/default_params.yaml --voxel-size 0.1
# or without installing:
python scripts/run_pipeline.py --input dendrite.tif --outdir results
```

Outputs: `dendrite_mask.tif`, `spine_mask.tif`, `dendrite_surface.stl`, `spines_surface.stl`, `spine_metrics.csv`, `params_snapshot.json`, `summary.json`.

## Re-import into Imaris

1. Open `dendrite_mask.tif` and `spine_mask.tif` as channels of the image.
2. Create one surface per channel.
3. Quantify by colocalization (e.g. spine surfaces versus dendrite surface).

## Tests

```bash
pytest
```

The end-to-end test builds a synthetic dendrite (cylinder radius 0.5 um, height 10 um, 5 spines with 0.15 um necks and 0.4 um heads) and checks 3 <= n_spines <= 7.

## Reproducibility

Thresholds live in `config/default_params.yaml` and are versioned with the code; each run writes `params_snapshot.json`. The pipeline has no randomness and is deterministic for a given input and parameters.
