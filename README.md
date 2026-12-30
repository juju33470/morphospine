# MorphoSpine

Reproducible geometric segmentation of dendrites versus dendritic spines from an Imaris surface export. No learning step: the result depends only on the input and a versioned YAML parameter file.

## Principle

1. Load a binary mask (TIFF) or a surface mesh (STL/VTK/PLY/OBJ, voxelized at the chosen pitch and filled).
2. Skeletonize in 3D (Lee thinning) and build the 26-connected skeleton graph (nodes = voxels of degree != 2).
3. For each branch, measure length and neck/head radii from the Euclidean distance transform.
4. Label a branch as spine if it has a free end, a length within [`min_branch_length_um`, `spine_max_length_um`], a head radius >= `spine_min_head_radius_um` and a head/neck ratio >= `spine_head_neck_ratio`; otherwise dendrite.
5. Assign every mask voxel to its nearest skeleton voxel to obtain the dendrite and spine masks, then export masks, surfaces and metrics.

## Installation

Python 3.10 à 3.12 (testé en CI sur 3.10 et 3.12 ; 3.12 recommandé, et requis pour utiliser requirements-lock.txt). Environnement reproductible figé (recommandé) :

```bash
python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements-lock.txt && pip install -e .[gui,test]
```

## Usage

```bash
morphospine --input dendrite.stl --outdir results --config config/default_params.yaml --voxel-size 0.1
# or without installing:
python scripts/run_pipeline.py --input dendrite.tif --outdir results
```

Outputs: `dendrite_mask.tif`, `spine_mask.tif`, `dendrite_surface.stl`, `spines_surface.stl`, `spine_metrics.csv`, `params_snapshot.json`, `summary.json`.

## Interface utilisateur

Deux niveaux :

- CLI `morphospine` : reproductible, scriptable, recommandé pour la publication.
- Viewer interactif `morphospine-view` (Napari, rendu 3D) : sliders visuels pour les 4 seuils (longueur max, rayon de tête min, ratio tête/cou, longueur de branche min), re-segmentation en direct, bouton d'export.

```bash
morphospine-view --input surface.stl --outdir results/
```

## Workflow complet (compatible Imaris 10 et 11)

1. Dans Imaris (10 ou 11) : surfaçage grossier du neurone Thy1, export du maillage en STL (format ouvert, identique en v10/v11).
2. Segmentation : `morphospine --input surface.stl --outdir results/` ou réglage visuel avec `morphospine-view`.
3. Export : `dendrite_mask.tif`, `spine_mask.tif` (TIF universel), surfaces STL, `spine_metrics.csv`.
4. Réimport dans Imaris 10 ou 11 : ouvrir chaque masque TIF comme canal, créer une surface par canal, puis quantifier les canaux magenta/cyan par colocalisation sur chaque compartiment.

Compatibilité : l'échange se fait uniquement via des formats ouverts (STL, TIF, CSV), lisibles identiquement par Imaris 10 et 11. Ne pas écrire de `.ims` directement (format dépendant de la version).

## Re-import into Imaris

1. Open `dendrite_mask.tif` and `spine_mask.tif` as channels of the image.
2. Create one surface per channel.
3. Quantify by colocalization (e.g. spine surfaces versus dendrite surface).

## Tests

```bash
pytest
```

The end-to-end test builds a synthetic dendrite (cylinder radius 0.5 um, height 10 um, 5 spines with 0.15 um necks and 0.4 um heads) and checks 3 <= n_spines <= 7.

## End-to-end workflow

### 1. In Imaris (10 or 11)

Build the coarse Thy1 surface with the standard surfacage.

Export the surface as STL (File > Export > Surface as STL) — or mask it into a channel (Surface > Mask All) and save the .ims.

### 2. Segment with MorphoSpine

CLI (reproducible, recommended for publications):

```bash
morphospine --input surface.stl --outdir results/ --voxel-size 0.1
```

Interactive threshold tuning (Napari 3D viewer with sliders):

```bash
morphospine-view --input surface.stl --outdir results/
```

Direct .ims in/out (experimental, method: shaft_first):

```bash
morphospine-ims --ims file.ims --surface surface.wrl --out result.ims
```

Outputs in results/: dendrite_mask.tif, spine_mask.tif, dendrite_surface.stl, spines_surface.stl, spine_metrics.csv (per-spine length, neck/head radii, ratio, centroid), params_snapshot.json, summary.json.

### 3. Back in Imaris (10 or 11)

Open each TIF mask as a new channel, create one surface per channel (threshold 128).

Quantify the magenta/cyan channels per compartment with Colocalization / Find Spots within Surface.

### 4. Validation against Imaris Filament (optional)

```bash
python scripts/evaluate.py --ims file.ims --csv results/spine_metrics.csv --origin Z Y X --size Z Y X
```

## Reproducibility

Thresholds live in `config/default_params.yaml` and are versioned with the code; each run writes `params_snapshot.json`. The pipeline has no randomness and is deterministic for a given input and parameters.

## Experimental: shaft-first method

Set `method: shaft_first` in the YAML config. The dendritic shaft is rebuilt first and the remaining components are reported as spines.

Evaluate against an Imaris Filament (TIFF input only):

```bash
python scripts/evaluate.py --ims file.ims --csv results/spine_metrics.csv --origin 0 0 0 --size 66 60 60
```

Requires `h5py`.

## Imaris workflow: `morphospine-ims` (experimental)

1. In Imaris, create the surface. Then either export it (`.wrl`, `.stl`, `.ply`, `.obj`) or use Mask All to write it into a new channel and save the `.ims`.
2. Run:

```bash
pip install -e ".[gui]"
morphospine-ims --ims file.ims --surface surface.wrl --out result.ims
# or: morphospine-ims --ims file.ims --mask-channel 3 --out result.ims
```

3. Adjust the sliders, click Segmenter, then export. `--no-gui` skips napari.
4. `result.ims` is a copy with two extra channels, Dendrite and Spine (0/255). In Imaris, create one surface per channel with threshold 128.
