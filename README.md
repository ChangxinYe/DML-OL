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
  <a href="#dataset-downloads">Datasets</a> &nbsp;·&nbsp;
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
│   ├── cub200/
│   │   └── CUB_200_2011/
│   │       ├── images/
│   │       ├── images.txt
│   │       └── image_class_labels.txt
│   ├── cars/
│   │   ├── car_ims/
│   │   └── cars_annos.mat
│   └── Inshop_Clothes/
│       ├── Img/
│       │   └── img/
│       └── Eval/
│           └── list_eval_partition.txt
├── checkpoints/             Downloaded weights (ignored by Git)
│   ├── baselines/           Retrieval models: 30 files
│   │   ├── cub/
│   │   │   ├── arcface.pt
│   │   │   ├── contextual.pt
│   │   │   ├── contrastive.pt
│   │   │   ├── dgml.pt
│   │   │   ├── margin.pt
│   │   │   ├── multisimilarity.pt
│   │   │   ├── proxynca.pt
│   │   │   ├── quadruplet.pt
│   │   │   ├── snr.pt
│   │   │   └── softmax.pt
│   │   ├── cars/
│   │   │   ├── arcface.pt
│   │   │   ├── contextual.pt
│   │   │   ├── contrastive.pt
│   │   │   ├── dgml.pt
│   │   │   ├── margin.pt
│   │   │   ├── multisimilarity.pt
│   │   │   ├── proxynca.pt
│   │   │   ├── quadruplet.pt
│   │   │   ├── snr.pt
│   │   │   └── softmax.pt
│   │   └── inshop/
│   │       ├── arcface.pt
│   │       ├── contextual.pt
│   │       ├── contrastive.pt
│   │       ├── dgml.pt
│   │       ├── margin.pt
│   │       ├── multisimilarity.pt
│   │       ├── proxynca.pt
│   │       ├── quadruplet.pt
│   │       ├── snr.pt
│   │       └── softmax.pt
│   ├── localization/        BBoxNN locators: 30 files
│   │   ├── cub/
│   │   │   ├── arcface.pt
│   │   │   ├── contextual.pt
│   │   │   ├── contrastive.pt
│   │   │   ├── dgml.pt
│   │   │   ├── margin.pt
│   │   │   ├── multisimilarity.pt
│   │   │   ├── proxynca.pt
│   │   │   ├── quadruplet.pt
│   │   │   ├── snr.pt
│   │   │   └── softmax.pt
│   │   ├── cars/
│   │   │   ├── arcface.pt
│   │   │   ├── contextual.pt
│   │   │   ├── contrastive.pt
│   │   │   ├── dgml.pt
│   │   │   ├── margin.pt
│   │   │   ├── multisimilarity.pt
│   │   │   ├── proxynca.pt
│   │   │   ├── quadruplet.pt
│   │   │   ├── snr.pt
│   │   │   └── softmax.pt
│   │   └── inshop/
│   │       ├── arcface.pt
│   │       ├── contextual.pt
│   │       ├── contrastive.pt
│   │       ├── dgml.pt
│   │       ├── margin.pt
│   │       ├── multisimilarity.pt
│   │       ├── proxynca.pt
│   │       ├── quadruplet.pt
│   │       ├── snr.pt
│   │       └── softmax.pt
│   ├── crnn/                Reconstruction models
│   │   ├── cars_1pct.pt
│   │   ├── cars_10pct.pt
│   │   └── cars_30pct.pt
│   ├── initialization/      Training only
│   │   └── cub-dgml.pt
│   └── projectors/          Contextual training only
│       ├── cub.pt
│       ├── cars.pt
│       └── inshop.pt
├── results/
│   ├── reference/           Paper results, reruns and checkpoint manifests
│   │   └── history/         Archived experiment logs and plots
│   └── runs/                Local training and evaluation outputs (ignored by Git)
│       ├── cub/margin/RUN_ID/
│       │   ├── metrics.json
│       │   └── summary.txt
│       ├── baselines/cub/margin/RUN_ID/
│       │   ├── config.json
│       │   ├── loss.csv
│       │   └── baseline.pt
│       ├── locators/cub/margin/RUN_ID/
│       │   ├── config.json
│       │   ├── loss.csv
│       │   └── locator.pt
│       ├── crnn/train/RUN_ID/
│       │   ├── config.json
│       │   ├── loss.csv
│       │   └── epoch_1.pt
│       └── crnn/eval/RUN_ID/
│           ├── config.json
│           └── metrics.json
├── paths.py                 Default paths, datasets and method names
├── train.py                 Train a standalone retrieval baseline
├── train_locator.py         Train a BBoxNN locator
├── training.py              Shared training settings and loop
├── evaluate.py              Evaluate one dataset and method
├── reproduce.py             Reproduce the retrieval tables
└── reconstruct.py           Train and evaluate CRNN on crop reconstruction
```

`datasets/`, `checkpoints/` and `results/runs/` are local directories excluded from Git. A fresh clone does not contain them. The dataset tree lists the required images and annotations; extract the datasets at those paths, preserving the capitalization shown above. Additional files from the dataset archives can remain in place.

The checkpoint tree lists all **63 evaluation files and four training-only initializers**. You only need the weights used by your command: `python evaluate.py cub margin --download`, for example, creates the directories and downloads `baselines/cub/margin.pt`, `localization/cub/margin.pt` and `localization/cub/dgml.pt` under `checkpoints/`. See [download and verification commands](#download-and-verify-weights) for other selections.

For manual downloads from [GitHub Releases](https://github.com/ChangxinYe/DML-OL/releases/tag/v1.0.0), rename each asset and place it at the corresponding local path. Release names join the path components with hyphens:

| Release asset | Local path from the repository root |
|:--|:--|
| `baselines-cub-margin.pt` | `checkpoints/baselines/cub/margin.pt` |
| `localization-cub-margin.pt` | `checkpoints/localization/cub/margin.pt` |
| `localization-cub-dgml.pt` | `checkpoints/localization/cub/dgml.pt` |
| `crnn-cars_1pct.pt` | `checkpoints/crnn/cars_1pct.pt` |
| `initialization-cub-dgml.pt` | `checkpoints/initialization/cub-dgml.pt` |
| `projectors-cub.pt` | `checkpoints/projectors/cub.pt` |

The [evaluation manifest](results/reference/checkpoints.json) and [training manifest](results/reference/training_checkpoints.json) contain every relative checkpoint path and its checksum. Run the [verification script](#download-and-verify-weights) after placing files manually.

The `results/runs/` branches show generated output examples. Training and evaluation create them automatically. `RUN_ID` is the timestamp printed by the command; replace `cub/margin` with the selected dataset and method. CRNN training writes one `epoch_N.pt` per epoch; baseline and locator training can save extra numbered snapshots with `--save-every`.

## Quick start

Run from the repository root with Python 3.12. We tested evaluation with PyTorch 2.6 and CUDA 12.6. Install that PyTorch build first to match the evaluation environment:

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
```

To check the [archived results](results/reference/history/README.md) without datasets or weights, run `python -m unittest discover -s tests -p test_history.py`.
Run all offline checks with `python -m unittest discover -s tests -v`.

### Dataset downloads

Download only the datasets you plan to use. The `--download` flag fetches model weights, not datasets.

| Dataset | Download | Where to put the files |
|:--|:--|:--|
| CUB-200-2011 (`cub`) | [CaltechDATA](https://data.caltech.edu/records/65de6-vp158) | Extract `CUB_200_2011.tgz` into `datasets/cub200/`. Keep the `CUB_200_2011/` folder intact. |
| Stanford Cars196 (`cars`) | [Kaggle mirror](https://www.kaggle.com/datasets/rvnrvn1/cars196) | Place `car_ims/` and `cars_annos.mat` together in `datasets/cars/`. The separate `cars_train/` and `cars_test/` archives use different filenames. |
| DeepFashion In-Shop (`inshop`) | [CUHK benchmark](https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion/InShopRetrieval.html) · [Access instructions](https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion.html) | Under `datasets/Inshop_Clothes/`, extract the standard `img.zip` into `Img/` to get `Img/img/`, and place `list_eval_partition.txt` in `Eval/`. |

### Dataset layout and custom paths

Use the original dataset annotations for class-disjoint retrieval. Do not use the classification train/test flags.

See [Code Layout](#code-layout) for the complete local dataset and checkpoint paths. To keep datasets and weights outside the repository, pass their root directories explicitly:

```bash
python evaluate.py cub margin --data-root /path/to/datasets --checkpoint-root /path/to/checkpoints --device cuda:0
```

The [verification script](scripts/checkpoints.py) also accepts `--source` for a directory URL containing the release assets.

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

The full retest with the released checkpoints reproduced the improvement or decline direction in **all 57 comparisons**, including the same **25/30** joint-training improvements and **27/27** DGML locator transfers.

[**Reproduction records**](results/reference/) · [Gain table](results/reference/module_gains.csv) · [Complete retest metrics](results/reference/module_gains.json) · [Test setup](results/reference/acceptance.md#full-retrieval-retest)

Each numeric cell below shows **paper / reproduced**. Recall@1 is in percent; gains are percentage points relative to the baseline in the same row. Each row uses the same retrieval network for baseline, joint and plug-and-play evaluation. The retest uses batch size 96 and the full test sets.

### CUB-200-2011

| Method | Baseline | Joint training | Joint gain | Plug-and-play | Transfer gain |
|:--|--:|--:|--:|--:|--:|
| DGML | 69.95 / 69.97 | 71.40 / 71.39 | +1.45 / +1.42 | - | - |
| Contextual | 74.96 / 74.95 | 76.49 / 76.25 | +1.53 / +1.30 | 76.23 / 76.16 | +1.27 / +1.22 |
| Margin | 65.16 / 65.18 | 66.61 / 66.56 | +1.45 / +1.38 | 66.23 / 66.22 | +1.07 / +1.05 |
| ProxyNCA | 63.96 / 63.96 | 66.12 / 66.09 | +2.16 / +2.13 | 65.53 / 65.56 | +1.57 / +1.60 |
| MultiSimilarity | 65.58 / 65.56 | 66.29 / 66.24 | +0.71 / +0.68 | 67.09 / 67.13 | +1.51 / +1.57 |
| ArcFace | 64.58 / 64.60 | 65.85 / 65.82 | +1.27 / +1.22 | 65.41 / 65.41 | +0.83 / +0.81 |
| Contrastive | 63.82 / 63.84 | 65.42 / 65.36 | +1.60 / +1.52 | 64.97 / 65.01 | +1.15 / +1.16 |
| SNR | 65.10 / 65.06 | 65.07 / 65.04 | **-0.03 / -0.02** | 65.31 / 65.31 | +0.21 / +0.25 |
| Softmax | 63.85 / 63.86 | 65.07 / 65.04 | +1.22 / +1.18 | 64.51 / 64.50 | +0.66 / +0.64 |
| Quadruplet | 63.28 / 63.32 | 64.44 / 64.53 | +1.16 / +1.22 | 64.56 / 64.57 | +1.28 / +1.25 |

### Cars196

| Method | Baseline | Joint training | Joint gain | Plug-and-play | Transfer gain |
|:--|--:|--:|--:|--:|--:|
| DGML | 88.64 / 88.56 | 90.01 / 89.92 | +1.37 / +1.36 | - | - |
| Contextual | 91.91 / 91.72 | 92.31 / 92.19 | +0.40 / +0.47 | 92.06 / 91.96 | +0.15 / +0.23 |
| Margin | 81.50 / 81.39 | 82.01 / 81.91 | +0.51 / +0.52 | 83.06 / 82.98 | +1.56 / +1.59 |
| ProxyNCA | 80.70 / 80.63 | 81.00 / 80.91 | +0.30 / +0.28 | 82.04 / 81.96 | +1.34 / +1.33 |
| MultiSimilarity | 84.21 / 84.12 | 84.47 / 84.39 | +0.26 / +0.27 | 85.78 / 85.66 | +1.57 / +1.54 |
| ArcFace | 78.90 / 78.81 | 78.09 / 78.03 | **-0.81 / -0.77** | 80.24 / 80.15 | +1.34 / +1.34 |
| Contrastive | 77.96 / 77.86 | 78.37 / 78.27 | +0.41 / +0.41 | 79.64 / 79.56 | +1.68 / +1.70 |
| SNR | 80.87 / 80.79 | 81.25 / 81.16 | +0.38 / +0.37 | 82.38 / 82.33 | +1.51 / +1.54 |
| Softmax | 81.99 / 81.90 | 81.30 / 81.23 | **-0.69 / -0.66** | 83.70 / 83.61 | +1.71 / +1.71 |
| Quadruplet | 77.59 / 77.52 | 76.80 / 76.78 | **-0.79 / -0.74** | 78.52 / 78.45 | +0.93 / +0.93 |

### In-Shop

| Method | Baseline | Joint training | Joint gain | Plug-and-play | Transfer gain |
|:--|--:|--:|--:|--:|--:|
| DGML | 87.06 / 87.06 | 89.89 / 89.90 | +2.83 / +2.84 | - | - |
| Contextual | 89.92 / 89.92 | 89.23 / 89.24 | **-0.69 / -0.68** | 90.60 / 90.59 | +0.68 / +0.67 |
| Margin | 89.78 / 89.79 | 90.64 / 90.63 | +0.86 / +0.84 | 90.65 / 90.65 | +0.87 / +0.87 |
| ProxyNCA | 86.23 / 86.23 | 87.98 / 87.99 | +1.75 / +1.76 | 87.50 / 87.51 | +1.27 / +1.28 |
| MultiSimilarity | 88.15 / 88.16 | 89.26 / 89.29 | +1.11 / +1.13 | 89.82 / 89.82 | +1.67 / +1.67 |
| ArcFace | 88.31 / 88.31 | 89.63 / 89.63 | +1.32 / +1.32 | 89.65 / 89.66 | +1.34 / +1.35 |
| Contrastive | 84.27 / 84.27 | 85.55 / 85.55 | +1.28 / +1.28 | 85.33 / 85.34 | +1.06 / +1.06 |
| SNR | 89.07 / 89.08 | 90.09 / 90.10 | +1.02 / +1.02 | 90.13 / 90.13 | +1.06 / +1.06 |
| Softmax | 81.34 / 81.35 | 83.67 / 83.70 | +2.33 / +2.34 | 83.88 / 83.89 | +2.54 / +2.53 |
| Quadruplet | 88.84 / 88.84 | 89.25 / 89.26 | +0.41 / +0.42 | 89.50 / 89.53 | +0.66 / +0.69 |

The Cars and In-Shop DGML rows above use the historical settings corresponding to the manuscript. The same released DGML weights also improve Recall@1 under standard evaluation:

| Standard DGML evaluation | Baseline | With locator | Gain (pp) |
|:--|--:|--:|--:|
| Cars196 | 88.57 | 89.89 | +1.32 |
| In-Shop | 88.86 | 89.90 | +1.04 |

[All reported results](results/reference/retrieval.csv) · [Evaluation protocols](results/reference/README.md) · [Earlier validation](results/reference/validation.csv) · [Training logs](results/reference/history/README.md) · [Original plots](results/reference/history/plots/README.md)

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
