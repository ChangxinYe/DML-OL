<h1 align="center">DML-OL</h1>

<p align="center">
  <strong>Towards Improved Deep Metric Learning via Unsupervised Object Location</strong><br>
  Changxin Ye &nbsp;·&nbsp; Yushan Zhang &nbsp;·&nbsp; Xinyi Xu &nbsp;·&nbsp; Wei Huangfu &nbsp;·&nbsp; Cheng Deng
</p>

<p align="center">
  <a href="https://ieeexplore.ieee.org/document/11208917"><img alt="IEEE ICME 2025 paper" src="https://img.shields.io/badge/IEEE_ICME-2025-00629B?style=flat-square"></a>
  <a href="https://doi.org/10.1109/ICME59968.2025.11208917"><img alt="DOI: 10.1109/ICME59968.2025.11208917" src="https://img.shields.io/badge/DOI-10.1109%2FICME59968.2025.11208917-3D5068?style=flat-square"></a>
  <a href="https://github.com/ChangxinYe/DML-OL/releases/tag/v1.0.0"><img alt="Download evaluation and training checkpoints" src="https://img.shields.io/badge/Checkpoints-v1.0.0-147D67?style=flat-square"></a>
  <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-147D67?style=flat-square"></a>
</p>

<p align="center">
  <a href="#method">Method</a> &nbsp;·&nbsp;
  <a href="#code-layout">Code Layout</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#pretrained-models">Pretrained models</a> &nbsp;·&nbsp;
  <a href="#train-a-baseline">Baseline training</a> &nbsp;·&nbsp;
  <a href="#train-a-locator">Locator training</a> &nbsp;·&nbsp;
  <a href="#crnn-reconstruction">CRNN reconstruction</a> &nbsp;·&nbsp;
  <a href="#results">Results</a> &nbsp;·&nbsp;
  <a href="results/reference/history/README.md">Experiment records</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

**DML-OL learns where to crop from class labels alone.** It brings objects to a more consistent scale before retrieval. Once trained, the locator can work with other pretrained retrieval models without fine-tuning them.

## Method

**Learning the crop.** [BBoxNN](dml_ol/bboxnn.py) predicts a box from the backbone's intermediate feature map. [CRNN](dml_ol/crnn.py) crops and resizes that map differentiably, so the retrieval loss can train the locator without annotated boxes.

<p align="center">
  <img src="assets/framework.png" width="820" alt="Training: the backbone produces a feature map, BBoxNN predicts a box, and CRNN resamples the map before the remaining backbone layers compute the embedding.">
</p>

**Using the crop.** At inference, we map the predicted box back to the input image, crop and resize it, then run the frozen retrieval model. This step needs no CRNN checkpoint.

**Why crop?** In the CUB experiment below, cropping to the annotated box raised Recall@1 from 69.95% to 72.33%. Replacing the background with noise did not yield the same gain. Varying object size reduced recall further, suggesting that scale matters for retrieval.

<p align="center">
  <img src="assets/motivation.png" width="680" alt="CUB Recall@1: original 69.95%, ground-truth crop 72.33%, noise padding 67.48%, varied scale 65.90%.">
</p>

### BBoxNN and CRNN architectures

BBoxNN uses two branches to estimate the horizontal and vertical coordinates and extents of a box.

<p align="center"><img src="assets/bboxnn.png" width="720" alt="Two branches predict the position and size of the bounding box along each axis."></p>

CRNN learns the sampling stride and interpolates neighboring feature values at each output position.

<p align="center"><img src="assets/crnn.png" width="720" alt="CRNN computes the sampling positions from the predicted box and resamples the input feature map."></p>

## Code Layout

```text
DML-OL/
├── dml_ol/                  Core DML-OL components
│   ├── bboxnn.py            Box prediction and image cropping
│   ├── crnn.py              Differentiable feature cropping and resizing
│   └── joint.py             Joint training of the locator and embedding network
├── baselines/               Retrieval models and metric learning objectives
│   ├── dgml/                Attentive grouping and group loss
│   ├── contextual/          Contextual model, hybrid loss and balanced sampler
│   ├── losses.py            Objectives for the other eight baselines
│   └── retrieval.py         Shared model factory
├── data_loaders/            Dataset splits, transforms and sampling
├── evaluation/              Checkpoint loading, ranking and retrieval metrics
├── scripts/                 Weight downloads, verification and archive tools
├── assets/                  Paper figures and visual examples
├── tests/                   Offline tests for models, training and records
├── datasets/                Local datasets (ignored by Git)
├── checkpoints/             Downloaded weights (ignored by Git)
├── results/
│   ├── reference/           Paper results, reruns and checkpoint manifests
│   │   └── history/         Archived experiment logs and plots
│   └── runs/                Local training and evaluation outputs (ignored by Git)
├── paths.py                 Default paths, datasets and method names
├── train.py                 Train a standalone retrieval baseline
├── train_locator.py         Train a BBoxNN locator
├── training.py              Shared training settings and loop
├── evaluate.py              Evaluate one dataset and method
├── reproduce.py             Reproduce the retrieval tables
└── reconstruct.py           Train and evaluate CRNN on crop reconstruction
```

## Quick start

Run from the repository root with Python 3.12. We tested evaluation with PyTorch 2.6 and CUDA 12.6. Install that PyTorch build first to match the evaluation environment:

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

To check the [archived results](results/reference/history/README.md) without datasets or weights, run `python -m unittest discover -s tests -p test_history.py`.
Run all offline checks with `python -m unittest discover -s tests -v`.

### Dataset layout and custom paths

Use the original dataset annotations for class-disjoint retrieval. Do not use the classification train/test flags.

```text
datasets/
  cub200/CUB_200_2011/   images/, images.txt, image_class_labels.txt
  cars/                  car_ims/, cars_annos.mat
  Inshop_Clothes/        Img/img/, Eval/list_eval_partition.txt
checkpoints/
  baselines/cub/         margin.pt
  localization/cub/      margin.pt, dgml.pt
```

Use the same checkpoint layout for `cars` and `inshop`. The [verification script](scripts/checkpoints.py) also accepts `--source` for a directory URL containing the release assets.

```bash
python evaluate.py cub margin --data-root /path/to/datasets --checkpoint-root /path/to/checkpoints --device cuda:0
```

### Pretrained models

[**Download v1.0.0**](https://github.com/ChangxinYe/DML-OL/releases/tag/v1.0.0) · [Evaluation checksums](results/reference/checkpoints.json) · [Training checksums](results/reference/training_checkpoints.json)

The release includes 30 retrieval models, 30 locators and 3 CRNN checkpoints (3.74 GiB), plus four training initializers (105 MiB). Use `--download` to fetch only missing files, or omit it to run offline. Evaluation never needs the four extra files.

**Evaluate Margin on CUB without training.** Place CUB-200-2011 under `datasets/cub200/CUB_200_2011/` as shown above. This command fetches only the Margin model and the Margin and DGML locators (about 161 MiB), verifies their checksums and runs all three protocols.

```bash
python evaluate.py cub margin --download
```

### Download and verify weights

Existing files are verified, not overwritten. Omit `--download` to check local files only.

```bash
python -m scripts.checkpoints --download --dataset cub --method margin
python -m scripts.checkpoints --download                  # 63 evaluation files
python -m scripts.checkpoints --training-only --download  # 4 extra training files
```

### Evaluation protocols

| Protocol | Locator | Example |
|:--|:--|:--|
| `base` | None | `python evaluate.py cub margin --protocol base --download` |
| `joint` | Trained with the target method | `python evaluate.py cars contextual --protocol joint --download` |
| `fixed` | Trained with DGML on the same dataset | `python evaluate.py inshop margin --protocol fixed --download` |

DGML is the source of the transferred locator, so it has only `base` and `joint` rows. Runs write `summary.txt` and `metrics.json` under `results/runs/`. Use `--max-samples 64` for a smoke test, not an accuracy comparison.

### Reproduce the retrieval tables

```bash
python reproduce.py table1 --download  # CUB and Cars: baseline vs joint
python reproduce.py table2 --download  # In-Shop: baseline vs joint
python reproduce.py table3 --download  # CUB and Cars: transfer from DGML
python reproduce.py table4 --download  # In-Shop: transfer from DGML
python reproduce.py all --datasets cub --methods margin contextual --download
```

Standard evaluation uses 8,131 Cars test images and an uncropped In-Shop baseline. For the [archived validation run](results/reference/validation.csv), use the historical DGML settings explicitly:

```bash
python reproduce.py all --download --batch-size 96 --cars-split historical --historical-gallery
```

## Train a baseline

[Train a retrieval model](train.py) from ImageNet weights without a locator, CRNN or DML-OL release files. All ten methods support `cub`, `cars` and `inshop`. Torchvision fetches the ImageNet weights on first use (ResNet50 V2 for Contextual, V1 for the other methods).

```bash
python train.py cub contextual
BASE=results/runs/baselines/cub/contextual/RUN_ID/baseline.pt
python evaluate.py cub contextual --baseline "$BASE" --protocol base
```

Replace `RUN_ID` with the timestamp printed by training. Each run writes its configuration, per-epoch loss, learning rate, successful optimizer update count and latest `baseline.pt`. Use `--save-every 10` for numbered snapshots. These are model weights, not optimizer snapshots. Add `--epochs 1 --batch-size 8 --max-batches 2` for a smoke test.

### Training settings and locator initialization

| Baseline | Epochs (CUB / Cars / In-Shop) | Batch size | Learning rate |
|:--|:--|:--|:--|
| DGML | 100 / 200 / 150 | 112 | 1e-5 |
| Contextual | 150 / 150 / 150 | 128 / 64 / 128 | 1.4e-4 / 8e-5 / 4e-5 |
| Other eight objectives | 150 | 112 | 1e-5 except MultiSimilarity on In-Shop (5e-6) |

See [training settings](training.py) and [historical runs](results/reference/history/README.md). The standard Cars split uses classes 1-98 for training. Keep `--cars-split` consistent between DGML training and evaluation.

DGML and Contextual accept a local baseline to initialize locator training. The Contextual checkpoint includes its training projector. The other eight methods initialize their locators directly from ImageNet, so use the local baseline only at evaluation time.

```bash
python train_locator.py cub contextual --baseline "$BASE" --download
LOC=results/runs/locators/cub/contextual/LOCATOR_RUN_ID/locator.pt
python evaluate.py cub contextual --baseline "$BASE" --locator "$LOC" --protocol joint
```

Replace `LOCATOR_RUN_ID` with the locator run timestamp. With a local baseline, this training command downloads only the CRNN if missing. Omit `--baseline` and `--locator` to evaluate the released models instead.

## Train a locator

[Train BBoxNN](train_locator.py) using class labels only. A fixed CRNN resamples the predicted region in the layer-3 feature map. The metric loss trains the locator, backbone and embedding head through that crop. At evaluation time, the exported locator crops **images** for the separately trained retrieval model.

```bash
python train_locator.py cub margin --download
python evaluate.py cub margin --protocol joint --download --locator results/runs/locators/cub/margin/RUN_ID/locator.pt
```

Replace `RUN_ID` with the timestamp printed by training. All methods use the 1% Cars CRNN. The training flag `--download` fetches missing release assets. Evaluation downloads the retrieval baseline, not a replacement locator.

### DGML and Contextual

```bash
python train_locator.py cub dgml --download
python train_locator.py cars contextual --download
```

| Method | Training objective | Batch size (CUB / Cars / In-Shop) | Epochs | Learning rate |
|:--|:--|:--|:--|:--|
| [DGML](baselines/dgml/loss.py) | Three group-wise margins and diversity | 112 / 112 / 112 | 150 / 150 / 300 | 1e-5 backbone, 3e-5 locator heads and grouping |
| [Contextual](baselines/contextual/loss.py) | Neighborhood similarity, contrastive margins and regularization | 128 / 64 / 128 | 160 / 150 / 150 | 1.4e-4 / 8e-5 / 4e-5 |

**Use the current master branch for training.** The v1.0.0 code tag predates the training entry point. With `--download`, CUB DGML fetches its original training initializer instead of the evaluation baseline. Contextual fetches the retrieval model and the dataset-specific 512-to-2048 projector. The runner verifies the checksums before loading and records the initialization in `config.json`.

DGML Cars defaults to training classes 1-98; `--cars-split historical` selects classes 1-101. The DGML initializer may already have seen some standard test classes. See the [split notes](results/reference/README.md).

### Other objectives and training outputs

All ten methods support `cub`, `cars` and `inshop`. The other eight objectives (`margin`, `proxynca`, `multisimilarity`, `arcface`, `contrastive`, `snr`, `softmax` and `quadruplet`) start from torchvision's ImageNet-1K V1 ResNet50 weights, downloaded if not cached.

For these eight methods the defaults follow the [archived training records](results/reference/history/localization/cub/margin.txt): 150 epochs, Adam, learning rate 1e-5, weight decay 4e-4, batch size 112, two images per class draw and seed 1. The backbone uses fixed batch normalization statistics. Training uses CUB classes 1-100, Cars classes 1-98 or the In-Shop training partition.

Each run writes `config.json`, `loss.csv` and the latest `locator.pt`, containing inference weights and the dataset, method, split, epoch and smoke-test status. Evaluation checks this metadata and marks evaluations of smoke-trained locators accordingly. Legacy locator state dicts remain supported. Use `--save-every 10` to keep additional snapshots. The final epoch is not necessarily the epoch selected in the original experiments. Neither the class sampling sequence nor retraining accuracy is guaranteed to match historical training exactly.

For a short pipeline check, add `--epochs 1 --batch-size 8 --max-batches 2`. To evaluate released weights instead, omit `--locator`.

## CRNN reconstruction

This separate experiment tests how accurately CRNN resamples a known crop. It uses 12 synthetic boxes per image, not object annotations or the class-disjoint retrieval splits.

Install the extra evaluation dependency and test the **1% Cars** checkpoint on held-out Cars images or all of CUB:

```bash
python -m pip install torchmetrics==1.6.1
python reconstruct.py eval cars --train-pct 1 --download
python reconstruct.py eval cub --train-pct 1 --download
```

### Training and test splits

| Cars training fraction | Images | Default batch | Cars test fractions | Transfer |
|:--|--:|--:|:--|:--|
| 1% | 161 | 2 | 99%, 90%, 70% | All CUB |
| 10% | 1,618 | 2 | 90%, 70% | All CUB |
| 30% | 4,855 | 16 | 70% | All CUB |

Training uses Adam, MSE, a learning rate of 0.01 and 300 epochs. The default seed is 1. The original 1% checkpoint was selected at epoch 299; the 10% and 30% checkpoints use epoch 300. Retraining need not reproduce the archived parameters exactly.

```bash
python reconstruct.py train --train-pct 1
python reconstruct.py eval cars --train-pct 1 --weights results/runs/crnn/train/RUN_ID/epoch_299.pt
python reconstruct.py eval cars --train-pct 10 --test-pct 70 --download
```

Replace `RUN_ID` with the timestamp printed by training. Keep the same training fraction and seed when evaluating local weights. Cars tests use the tail of the shuffled image list; `--test-pct` defaults to the entire held-out portion. CUB uses all 11,788 images. Use `--max-samples 8` for a smoke test only.

The runner scores normalized RGB channels separately and averages batch metrics. Results under `results/runs/crnn/` keep fresh measurements separate from the [paper and archived values](results/reference/reconstruction.csv). Two MSE entries for the 10% checkpoint differ between the paper and the logs; see the [reference notes](results/reference/README.md).

## Results

The ICME paper studied DGML and Contextual. The extended manuscript compares **10 baselines on three datasets**. Joint training improved Recall@1 in **25 of 30** comparisons. Transferring a DGML locator improved Recall@1 in **27 of 27** reported comparisons, covering nine other models per dataset.

**Selected Recall@1 (%) from the extended manuscript.** Each row uses the same retrieval network for all three evaluations. Parentheses show the change from baseline in percentage points.

| Dataset | Retrieval model | Baseline | Joint training | Plug-and-play |
|:--|:--|--:|--:|--:|
| CUB-200-2011 | Contextual | 74.96 | **76.49** (+1.53) | 76.23 (+1.27) |
| Cars196 | Contextual | 91.91 | **92.31** (+0.40) | 92.06 (+0.15) |
| In-Shop | Margin | 89.78 | 90.64 (+0.86) | **90.65** (+0.87) |

[All reported results](results/reference/retrieval.csv) · [Evaluation protocols](results/reference/README.md) · [Independent reruns](results/reference/validation.csv) · [Training logs](results/reference/history/README.md) · [Original plots](results/reference/history/plots/README.md)

### Retrieval examples

<p align="center">
  <img src="assets/retrieval-cub.png" width="412" alt="CUB query, class 118. Contextual retrieves class 130; adding DML-OL retrieves class 118.">
  <img src="assets/retrieval-cars.png" width="412" alt="Cars query, class 100. Contextual retrieves class 172; adding DML-OL retrieves class 100.">
</p>
<p align="center"><sub>Top-1 retrieval on CUB and Cars. Red and green mark incorrect and correct matches. Blue outlines the predicted region.</sub></p>

### Localization examples

The released Contextual locators predict the **red** boxes. **Green** boxes show ground truth on CUB and Cars. We mapped predictions back to the original images to preserve their aspect ratios.

**CUB-200-2011** · [Original 25-image grid](assets/localization-cub.jpg)

<p align="center"><img src="assets/localization-cub-examples.jpg" width="820" alt="CUB-200-2011: four predicted boxes compared with ground truth at the original aspect ratios."></p>

**Cars196** · [Original 25-image grid](assets/localization-cars.jpg)

<p align="center"><img src="assets/localization-cars-examples.jpg" width="820" alt="Cars196: four predicted boxes compared with ground truth at the original aspect ratios."></p>

**In-Shop** · [Original 25-image grid](assets/localization-inshop.jpg)

<p align="center"><img src="assets/localization-inshop-examples.jpg" width="820" alt="In-Shop: six predicted clothing regions at the original aspect ratios."></p>

### CUB Margin rerun

Recall@1 (%) on all 5,924 CUB test images, using the default batch size of 64:

| Source | Baseline | Joint training | Plug-and-play |
|:--|--:|--:|--:|
| [Extended manuscript](results/reference/retrieval.csv) | 65.16 | 66.61 | 66.23 |
| Example rerun | 65.16 | 66.56 | 66.19 |

The summary compares your run with both the paper and the archived log. Small differences are possible; see the [evaluation notes](results/reference/README.md).

### CRNN reconstruction results

[Paper and logged measurements](results/reference/reconstruction.csv) · [All nine reruns](results/reference/reconstruction_validation.csv) · [Original evaluation excerpts](results/reference/history/reconstruction.csv)

## Citation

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

## Acknowledgments

We thank the authors and contributors of the following projects for sharing the implementations behind our experiments:

- [DGML](https://github.com/XinyiXuXD/DGML-master) provided the attentive grouping model used in our DGML experiments.
- [Metric Learning Using Contextual Similarity](https://github.com/Chris210634/metric-learning-using-contextual-similarity) provided the Contextual baseline and its 224 × 224 training setup.
- [Revisiting Deep Metric Learning in PyTorch](https://github.com/Confusezius/Revisiting_Deep_Metric_Learning_PyTorch) provided the training framework, sampling strategies and loss implementations for the other eight baselines.

We also thank the authors of [Deep Metric Learning Baselines](https://github.com/Confusezius/Deep-Metric-Learning-Baselines), credited by both DGML and Revisiting, and [Proxy Anchor](https://github.com/sung-yeon-kim/Proxy-Anchor-CVPR2020), whose training setup informed the Contextual implementation.

[MIT License](LICENSE) · [Third-party notices](THIRD_PARTY.md) · [Questions and issues](https://github.com/ChangxinYe/DML-OL/issues)
