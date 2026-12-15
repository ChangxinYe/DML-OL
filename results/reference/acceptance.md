# Runtime acceptance checks

Checks performed on 2026-12-14 using a separate checkout and real datasets.
Training checks below are short pipeline runs, not complete retraining experiments.

## Environments

The existing evaluation environment uses Python 3.12.7, PyTorch 2.6.0+cu126
and torchvision 0.21.0+cu126 on NVIDIA RTX 4090 GPUs.

A new virtual environment, without system site packages, was installed from
`requirements.txt`, plus the documented optional `torchmetrics==1.6.1`.
This resolved to PyTorch 2.6.0+cu124 and torchvision 0.21.0+cu124, with
NumPy 1.26.4, SciPy 1.13.1 and Pillow 10.4.0. The README now explicitly
selects the CUDA 12.6 wheels before installing the remaining requirements.

## Check coverage

- All 35 offline tests pass in both environments. These include archived log
  verification, checkpoint compatibility and scheduler behavior after skipped
  AMP updates.
- On CUB, each of the ten methods is trained as a baseline and as a locator,
  then evaluated using the newly saved baseline and locator. Each run uses one
  epoch, batch size 8 and two batches, or eight batches for Contextual to allow
  AMP scale adjustment. Evaluations use 64 test images.
- DGML and Contextual additionally exercise the same training and loading
  sequence on Cars and In-Shop.
- Every training run must record at least one successful optimizer update.
  Evaluation records must retain the smoke-test status and omit paper comparisons.
  A short-trained Margin locator is additionally evaluated on all 5,924 CUB test
  images to confirm that full-dataset evaluation still retains this status.
- The separate released CUB DGML and Contextual training initializers are
  loaded and used in eight-batch locator runs. The four training-only assets
  pass checksum verification.
- CRNN is trained for one epoch on two Cars images, then reloaded for evaluation.
  The released CRNN is also evaluated on two held-out Cars images.
- An empty checkpoint directory is populated through the public Release download
  path. All three required files pass checksum verification before full CUB
  Margin evaluation on 5,924 images, with batch size 64.

## Full CUB Margin evaluation

Recall@1 (%), using the same released weights and dataset:

| Environment | Baseline | Joint | Plug-and-play |
|---|---:|---:|---:|
| Existing CUDA 12.6 environment | 65.1587 | 66.5598 | 66.1884 |
| Fresh default CUDA 12.4 installation | 65.0574 | 66.6779 | 66.2053 |

These are separate runtime measurements. The fresh installation validates the
installation and evaluation pipeline; it does not establish numerical equivalence
with the archived runtime. Neither run replaces the manuscript values or the
[earlier validation snapshot](validation.csv).

## Full retrieval retest

The published checkpoints were tested again on 2026-12-14 at code commit
`e2231be`, using the existing CUDA 12.6 environment, batch size 96 and two
data-loading workers. All 87 standard protocol evaluations completed on the
full test sets. Four additional evaluations cover the historical DGML Cars
split and In-Shop gallery preprocessing.

| Dataset | Same-method locator improves | DGML locator transfer improves |
|---|---:|---:|
| CUB | 9 / 10 | 9 / 9 |
| Cars | 7 / 10 | 9 / 9 |
| In-Shop | 9 / 10 | 9 / 9 |
| Total | 25 / 30 | 27 / 27 |

The gain or decline direction matches the manuscript in all 57 comparisons.
The five same-method declines are CUB SNR, Cars ArcFace, Cars Quadruplet,
Cars Softmax and In-Shop Contextual. The two additional historical DGML
comparisons also retain positive gains and are excluded from the table above.

The [gain table](module_gains.csv) records each baseline, cropped Recall@1 and
gain in percentage points. The [complete evaluation records](module_gains.json)
preserve all metrics, image counts, environment versions and local run paths.
Use these commands with the released weights:

```bash
python reproduce.py all --download --data-root /path/to/datasets --batch-size 96 --workers 2
python reproduce.py all --datasets cars inshop --methods dgml --download --data-root /path/to/datasets --batch-size 96 --workers 2 --cars-split historical --historical-gallery
```

## Additional weight tracing

The CUB Contextual locator in the training run `2024-12-23-07-26-26`, whose
[log is archived here](history/localization/cub/contextual.txt), was also exported
and tested with the released Contextual retriever. It gives Recall@1 of 76.0804%
on all 5,924 test images, batch size 96, in the existing CUDA 12.6 environment.
It therefore does not resolve the manuscript's 76.49% result. The released alias
and this training-directory checkpoint must not be treated as equivalent.

The [outstanding discrepancies](README.md#outstanding-discrepancies) remain open.
The acceptance checks establish runnable training and inference paths, not exact
retraining accuracy or an exact historical checkpoint match for every paper row.
