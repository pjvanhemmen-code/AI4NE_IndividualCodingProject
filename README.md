# Classifying drivers of deforestation in Indonesia

Individual coding project for *AI for Nature and Environment* (Tilburg University, 2026), by Joran van Hemmen.

- **Report:** <https://pjvanhemmen-code.github.io/AI4NE_proposal/report.html>
- **Presentation (video):** [<https://youtu.be/2x09ddJih0o>](https://youtu.be/2x09ddJihOo?si=O4ue6P5lC8ZDKwzL)

Given a Landsat 8 image of a forest-loss event in Indonesia, predict what the forest was cleared for:
**plantation**, **smallholder agriculture**, **grassland/shrubland** or **other**. Four models are compared on the
official, spatially separated ForestNet test set (668 events):

| Model | Test macro-F1 |
|---|---|
| Majority-class baseline | 0.14 |
| Random forest on per-band statistics (R, G, B, NIR, SWIR1, SWIR2, NDVI) | 0.57 |
| Logistic regression on frozen, ImageNet-pretrained ResNet-18 features (main model) | 0.65 |
| Same, plus the band statistics | 0.68 |

## Files

| Path | What it is |
|---|---|
| `analysis.ipynb` | Notebook the report is written in (text and code) |
| `report.qmd` / `report.html` | Computational report: Quarto source (converted from the notebook) and rendered page |
| `src/features.py` | Extracts band statistics and ResNet-18 features for all events (run once) |
| `results/features.npz`, `results/meta.csv`, `results/rgb_stretch.npy` | Cached features, metadata and contrast-stretch values used by the report |
| `proposal.qmd` | Project proposal |

## Reproduce

1. Download the ForestNet dataset (<http://download.cs.stanford.edu/deep/ForestNetDataset.zip>, project page:
   <https://stanfordmlgroup.github.io/projects/forestnet>) and unzip it to `deep/downloads/ForestNetDataset/`.
2. Download the ResNet-18 weights to `weights/`:
   <https://github.com/huggingface/pytorch-image-models/releases/download/v0.1-rsb-weights/resnet18_a1_0-d63eafa0.pth>
3. Install the requirements: `pip install torch torchvision scikit-learn pandas matplotlib pillow jupyter`
4. Extract the features (about 10–20 minutes on a laptop CPU): `python src/features.py`
5. Build the report:
   ```bash
   quarto convert analysis.ipynb --output report.qmd
   quarto render report.qmd
   ```

Steps 2–4 can be skipped because `results/` is included; the report then only needs the dataset for the example images.

## Data and licences

- ForestNet (Irvin et al., 2020): annotations CC BY 4.0, Landsat 8 imagery public domain. The dataset is not included
  in this repository.
- ResNet-18 weights: timm (Wightman et al., 2021), Apache 2.0. Not included in this repository.
- Code in this repository: MIT licence (see `LICENSE`).

Irvin, J., et al. (2020). ForestNet: Classifying drivers of deforestation in Indonesia using deep learning on satellite
imagery. *NeurIPS 2020 Workshop on Tackling Climate Change with Machine Learning*. <https://arxiv.org/abs/2011.05479>
