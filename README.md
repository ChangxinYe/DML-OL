# DML-OL: Deep Metric Learning via Unsupervised Object Location

> Published at IEEE ICME 2025. This repository also covers the extended manuscript.

[![ICME 2025](https://img.shields.io/badge/ICME-2025-00629B.svg)](https://ieeexplore.ieee.org/document/11208917)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FICME59968.2025.11208917-blue.svg)](https://doi.org/10.1109/ICME59968.2025.11208917)
![Code](https://img.shields.io/badge/Code-Evaluation-blue.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Official repository for **“Towards Improved Deep Metric Learning via Unsupervised Object Location”** by Changxin Ye, Yushan Zhang, Xinyi Xu, Wei Huangfu, and Cheng Deng.

[[IEEE Xplore](https://ieeexplore.ieee.org/document/11208917)] [[DOI](https://doi.org/10.1109/ICME59968.2025.11208917)]

## Overview

Deep metric learning benefits from focusing on the target object, but manually annotated bounding boxes are expensive. **DML-OL** learns to locate and normalize the target object without bounding-box annotations:

- **BBoxNN** predicts the target bounding box from intermediate feature maps.
- **CRNN** performs differentiable crop-and-resize on the predicted region.
- A **semantic-consistency pretext task** enables end-to-end training without ground-truth bounding boxes.
- The resulting modules can also be transferred to existing metric-learning models in a **plug-and-play** manner.

Our analysis suggests that the benefit of cropping primarily comes from reducing variations in object scale, rather than simply removing background content.

## Framework

<p align="center">
  <img src="assets/framework.png" width="92%" alt="Overall framework of DML-OL">
</p>

An input image is processed by the early backbone layers to obtain intermediate feature maps. BBoxNN predicts the target location, CRNN differentiably crops and resizes the feature maps, and the remaining backbone layers produce the final embedding. Semantic consistency provides the supervision for learning object localization.

## Quick Start

This checkout supports **evaluation without retraining**. The checkpoint manifest is
included; model assets have not been published yet. A fresh clone alone is not sufficient.
The original research workspace is not needed for evaluation.

Tested with Python 3.12 and PyTorch 2.6 on CUDA. From the repository root:

```bash
python -m pip install -r requirements.txt
python -m scripts.checkpoints --dataset cub --method margin
python evaluate.py cub margin
python evaluate.py cars contextual --protocol joint
python evaluate.py inshop margin --protocol fixed
```

The first command after installation verifies local weights. Once a release is available,
add `--source "$RELEASE_ASSET_URL"` to that command to download missing files from the
release asset directory. Each file is checked against its SHA-256. Only select models
whose distribution you are authorized to use.

### Data and checkpoints

Use the original dataset annotations, not the official classification train/test flags.
Set `--data-root` and `--checkpoint-root` to change these defaults:

```text
datasets/
  cub200/CUB_200_2011/   images/, images.txt, image_class_labels.txt
  cars/                  car_ims/, cars_annos.mat
  Inshop_Clothes/        Img/img/, Eval/list_eval_partition.txt
checkpoints/
  baselines/cub/         margin.pt, contextual.pt, ...
  localization/cub/      margin.pt, dgml.pt, ...
  crnn/                  cars_1pct.pt, cars_10pct.pt, cars_30pct.pt
```

The same model layout applies to `cars` and `inshop`. By default evaluation compares
the original embedding model (`base`), its own trained locator (`joint`), and the
DGML locator (`fixed`). DGML itself has only the first two rows. At inference, BBoxNN
predicts a box on a 14 x 14 feature map. The box is mapped back to the input image,
cropped and resized before applying the frozen retrieval model. CRNN is only needed
for differentiable training and reconstruction experiments.

Use `--device cuda:0` or `--device cpu`, and `--max-samples 64` for a smoke test.
Each run produces `summary.txt` and `metrics.json` under `results/runs/`.
Full runs compare measured metrics against the [reference records](results/reference/README.md).
The [archived run index](results/reference/history/README.md) links each comparison to
the original training settings, logged curves and evaluation excerpts.

### Paper comparisons

```bash
python reproduce.py table1  # CUB and Cars, base vs joint
python reproduce.py table2  # In-Shop, base vs joint
python reproduce.py table3  # CUB and Cars, transfer from DGML
python reproduce.py table4  # In-Shop, transfer from DGML
python reproduce.py all --datasets cub --methods margin contextual
```

By default Cars uses 8,131 test images. The archived DGML evaluation used 7,925.
Use `--cars-split historical` to reproduce that selection for DGML only.
See [split and checkpoint caveats](results/reference/README.md) before comparing results.

### Code layout

| Path | Purpose |
|---|---|
| `dml_ol/` | BBoxNN, image cropping and differentiable CRNN |
| `baselines/` | DGML, Contextual and eight ResNet50 retrieval baselines |
| `data_loaders/` | CUB, Cars and In-Shop evaluation splits |
| `evaluation/` | Model loading, ranking and metrics |
| `paths.py` | Shared paths and model identifiers |
| `scripts/` | Checkpoint verification and maintainer import tools |
| `results/reference/` | Reported metrics, historical logs and hashes |

## From ICME to the Extended Manuscript

The ICME paper establishes the core DML-OL framework and evaluates it with two strong baselines. The extended journal manuscript further includes:

- evaluation with **10 mainstream deep metric learning frameworks**;
- experiments on **CUB-200-2011, Cars196, and In-Shop Clothes Retrieval**;
- a **pretrained plug-and-play setting** that requires no additional baseline training;
- expanded theoretical analysis, ablations, reconstruction studies, and qualitative results.

## Main Results from the Extended Manuscript

Representative Recall@1 values reported in the manuscript are shown below. Gains are percentage points.

| Protocol | Dataset | Baseline | Baseline R@1 | + DML-OL R@1 | Gain |
|:--|:--|:--|--:|--:|--:|
| Joint training | CUB-200-2011 | Contextual | 74.96 | **76.49** | **+1.53** |
| Joint training | Cars196 | Contextual | 91.91 | **92.31** | **+0.40** |
| Joint training | In-Shop | Margin | 89.78 | **90.64** | **+0.86** |
| Plug-and-play | CUB-200-2011 | Proxy-NCA | 63.96 | **65.53** | **+1.57** |
| Plug-and-play | Cars196 | Multisimilarity | 84.21 | **85.78** | **+1.57** |
| Plug-and-play | In-Shop | Margin | 89.78 | **90.65** | **+0.87** |

The plug-and-play study reuses a dataset-specific DGML locator without fine-tuning the target retrieval model.

## Unsupervised Object Localization

<p align="center">
  <img src="assets/localization-cub.jpg" width="78%" alt="Predicted and ground-truth bounding boxes on CUB-200-2011">
</p>

Qualitative results on CUB-200-2011. **Red** boxes are predicted by BBoxNN and **green** boxes are ground-truth annotations used only for visualization—not for training the localization module.

## Development

Run `python -m unittest discover -s tests -v` for offline tests. Training recipes,
the reconstruction benchmark runner and public weight hosting are not included yet.

## Citation

If this work is useful in your research, please cite the ICME paper:

```bibtex
@inproceedings{ye2025dmlol,
  author    = {Changxin Ye and Yushan Zhang and Xinyi Xu and Wei Huangfu and Cheng Deng},
  title     = {Towards Improved Deep Metric Learning via Unsupervised Object Location},
  booktitle = {2025 IEEE International Conference on Multimedia and Expo (ICME)},
  pages     = {1--6},
  year      = {2025},
  doi       = {10.1109/ICME59968.2025.11208917}
}
```

## Contact

For questions about the paper or the upcoming code release, please open an issue in this repository.

## License

This project is released under the [MIT License](LICENSE).
