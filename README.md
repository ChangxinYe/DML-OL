# DML-OL: Deep Metric Learning via Unsupervised Object Location

> 🎉 **Our paper has been officially published at IEEE ICME 2025!** An extended version of DML-OL is currently **under review at IEEE Transactions on Image Processing (TIP)**.

[![ICME 2025](https://img.shields.io/badge/ICME-2025-00629B.svg)](https://ieeexplore.ieee.org/document/11208917)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FICME59968.2025.11208917-blue.svg)](https://doi.org/10.1109/ICME59968.2025.11208917)
![TIP extension](https://img.shields.io/badge/TIP_Extension-Under_Review-orange.svg)
![Code](https://img.shields.io/badge/Code-Preparing-lightgrey.svg)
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

## From ICME to the TIP Extension

The ICME paper establishes the core DML-OL framework and evaluates it with two strong baselines. The extended journal manuscript further includes:

- evaluation with **10 mainstream deep metric learning frameworks**;
- experiments on **CUB-200-2011, Cars196, and In-Shop Clothes Retrieval**;
- a **pretrained plug-and-play setting** that requires no additional baseline training;
- expanded theoretical analysis, ablations, reconstruction studies, and qualitative results.

## Main Results from the Extended Manuscript

Representative Recall@1 results are shown below. All values are percentages. These results belong to the TIP extension currently under review.

| Protocol | Dataset | Baseline | Baseline R@1 | + DML-OL R@1 | Gain |
|:--|:--|:--|--:|--:|--:|
| Joint training | CUB-200-2011 | Contextual | 74.96 | **76.49** | **+1.53** |
| Joint training | Cars196 | Contextual | 91.91 | **92.31** | **+0.40** |
| Joint training | In-Shop | Margin | 89.78 | **90.64** | **+0.86** |
| Plug-and-play | CUB-200-2011 | Proxy-NCA | 63.96 | **65.53** | **+1.57** |
| Plug-and-play | Cars196 | Multisimilarity | 84.21 | **85.78** | **+1.57** |
| Plug-and-play | In-Shop | Margin | 89.78 | **90.65** | **+0.87** |

Across the extended evaluation, DML-OL generally provides improvements of approximately **1%–3%** over a broad range of baselines and metrics. In the plug-and-play study, the pretrained BBoxNN and CRNN are transferred to the target baseline and kept frozen during evaluation.

## Unsupervised Object Localization

<p align="center">
  <img src="assets/localization-cub.jpg" width="78%" alt="Predicted and ground-truth bounding boxes on CUB-200-2011">
</p>

Qualitative results on CUB-200-2011. **Red** boxes are predicted by BBoxNN and **green** boxes are ground-truth annotations used only for visualization—not for training the localization module.

## Code Release

The repository is being prepared for public release. We plan to provide:

- [ ] environment and dependency instructions;
- [ ] dataset preparation scripts;
- [ ] training and evaluation code;
- [ ] pretrained BBoxNN/CRNN modules and checkpoints;
- [ ] reproducible configurations for the reported baselines.

Please watch this repository for updates.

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
