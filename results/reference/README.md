# Reference results

[Runtime acceptance checks](acceptance.md) cover installation in a fresh environment,
short training and reload tests, public checkpoint downloads and a full CUB Margin run.

## Tracing a result

Start with the [run index](history/README.md). Each retrieval row links to the training
records for its embedding model and, if applicable, its locator. The records include
available configuration, loss and evaluation logs; some original runs saved only a
subset of metrics. Source SHA-256 values refer to the unmodified files, before masking
machine paths and credentials. Epoch numbers are recorded only where known; a blank
does not mean epoch zero. A shared filename alone does not establish a weight match.

- [Evaluation excerpts](history/evaluation.csv) preserve the exact selected text lines.
  For split CSV logs the mAP column comes from the same line of the companion
  Data_Test_discriminative_mAP_1000.csv. Recalls are fractions. Contextual logs mAP in
  percent; the other implementations log it as a fraction.
- [CRNN excerpts](history/reconstruction.csv) identify the full run behind each metric.
  [Earlier 10% runs](history/alternate_crnn.txt) have MSE values close to the paper but
  different PSNR and SSIM. They are separate evidence, not replacements.
- [Pretraining stages](history/stages.csv) cover three datasets, three variants and
  150 epochs each. [Sensitivity](history/sensitivity.csv) uses the plotting script
  and MLUCS slides 7, 8, 11 and 12. Only the Cars points have corresponding original
  test logs here. [Motivation](history/motivation.csv) uses the evaluation outputs
  embedded in slides 13, 14, 15 and 17 of the BBoxNN experiment presentation.

Run `python -m unittest discover -s tests -p test_history.py` to check the excerpts
against the log columns without model weights. For maintainers, running
`python -m scripts.archive_records /path/to/original/workspace` also requires the
private provenance CSVs under `archive/`. It preserves local byte copies under
`archive/originals/` and refuses to overwrite a changed snapshot.

- [retrieval.csv](retrieval.csv): manuscript and archived measurements in percent, for 30 baselines, 30 same-method locators and 27 transfers from DGML. Duplicate rows across tables appear once.
- [validation.csv](validation.csv): full test runs of the converted weights, not a copy of the archived logs. Differences are measured minus reference, in percentage points. This snapshot uses the historical protocols described below. Out of 87 Recall@1 values, 79 differ from the manuscript by at most 0.10 pp; the largest absolute difference is 0.241 pp (CUB Contextual joint).
- [module_gains.csv](module_gains.csv): the 2026-12-14 full retrieval retest, comparing each baseline with its same-method and DGML locators. Recall@1 is in percent and gains are percentage points. The 30 standard rows give 25/30 same-method improvements and 27/27 DGML transfers; two additional rows preserve the historical DGML settings.
- [module_gains.json](module_gains.json): complete metrics, split sizes, runtime versions, tested code commit and source run paths for that retest. All 87 standard evaluations and four additional historical evaluations completed. The improvement or decline direction agrees with the manuscript in all 57 comparisons; see the [acceptance report](acceptance.md#full-retrieval-retest).
- [checkpoints.json](checkpoints.json): size in bytes, SHA-256 of the inference file, and SHA-256 of its source. Release asset names replace path separators with hyphens.
- [training_checkpoints.json](training_checkpoints.json): the separate CUB DGML training initializer and the three Contextual projectors. The [archive exporter](../../scripts/export_training_weights.py) extracts these from the original runs. They are not required for evaluation.
- [reconstruction.csv](reconstruction.csv): transcribed CRNN paper and log records, not new validation runs. For 10% Cars training, the reported MSE for 90% Cars and CUB differs from the runs matching PSNR and SSIM.
- [reconstruction_validation.csv](reconstruction_validation.csv): all nine reconstruction
  evaluations with the v1.0.0 checkpoints, seed 1 and TorchMetrics 1.6.1 on CUDA.
  The reported batches count original images, each expanded into 12 crops.
  Use the [reconstruction commands](../../README.md#crnn-reconstruction) to rerun them.
  For the 10% checkpoint, measured MSE was 0.003073 on 90% Cars and 0.001458 on
  all CUB images. These agree more closely with the logs than the manuscript.

## Evaluation

The validation run used NVIDIA RTX 4090 GPUs, batch size 96, PyTorch 2.6.0+cu126,
torchvision 0.21.0 and Python 3.12. The equivalent command is:

```bash
python reproduce.py all --batch-size 96 --cars-split historical --historical-gallery
```

The two historical flags apply to DGML only. For standard evaluation omit them.
The evaluator never uses reference values for predictions or ranking.
Do not use a sample-limited run for accuracy comparisons.

- **CUB**: 5,924 images, classes 101-200, self matches excluded.
- **Cars**: 8,131 images, classes 99-196. The historical DGML test used 7,925 images, classes 102-196.
  The original DGML loader appears to have assigned three additional classes to training.
  The DGML locator may therefore have seen standard test classes when used for transfer.
  Treat Cars transfer results as historical until a clean-split locator is verified.
- **In-Shop**: 14,218 queries and 12,612 gallery images. The archived DGML baseline applied
  the locator to the gallery only. This gives 87.0587 R@1. With neither side cropped the
  measured baseline is 88.8592; cropping both sides gives 89.9001. The asymmetric baseline
  is available only for historical comparison and should not be interpreted as a plain baseline.

For CUB and Cars the historical mAP definitions differ across model families.
After removing self matches, DGML uses a cutoff equal to the original class size;
the eight other non-Contextual baselines use a cutoff of 1,000. Both divide by
the original class size. Contextual uses the complete ranking and divides by the
number of remaining positives. Compare changes within a method.

## Outstanding discrepancies

The following differences exceed one unit of the displayed precision. The archive keeps
reported values and logged measurements separate.

| Experiment | Metric | Paper | Archived |
|---|---|---:|---:|
| Cars Contrastive joint | R@4 | 94.25 | 91.095806 |
| Cars Contrastive joint | mAP | 31.80 | 29.555272 |
| CUB ArcFace base | R@4 | 84.16 | 84.334909 |
| CRNN 10% Cars to 90% Cars | MSE | 0.0061 | 0.003062 |
| CRNN 10% Cars to CUB | MSE | 0.0032 | 0.001457 |

- Cars Contrastive joint: the manuscript reports R@4 of 94.25 and mAP of 31.80;
  the archived run and the new evaluation both give approximately 91.10 and 29.55.
- In-Shop Multisimilarity joint: the paper row matches training log index 116, while
  the available best retrieval checkpoint for the locator records epoch 113.
- CUB ArcFace baseline R@4 differs from the archived log. CUB Contextual uses
  the epoch 49 retrieval model; the archived locator alias differs from the
  model in the matching training directory. The manifest identifies the tested files.

The original training checkpoints contain training objects and are not required at inference.
Historical records do not imply a numerically exact match under a different runtime.
