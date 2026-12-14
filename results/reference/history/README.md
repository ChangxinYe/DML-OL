# Archived runs

[Original PNG and SVG plots](plots/README.md)

Each link in the last two columns opens the corresponding training record, not a weight file.
For raw evaluation excerpts use [evaluation.csv](evaluation.csv) in the same row order.
The line column counts from 1 in the original source, including any CSV header.
See [protocol and checkpoint caveats](../README.md) before comparing results.

[Training inventory](training.csv) | [CRNN evaluation](reconstruction.csv) | [Motivation](motivation.csv) | [Stage curves](stages.csv) | [Sensitivity](sensitivity.csv)

## Retrieval

| Dataset | Method | Protocol | Paper R@1 | Log R@1 | Rerun R@1 | Retriever | Locator |
|---|---|---|---:|---:|---:|---|---|
| cars | arcface | base | 78.9 | 78.9079 | 78.8095 | [arcface](baselines/cars/arcface.txt) | - |
| cars | arcface | joint | 78.09 | 78.0962 | 78.0347 | [arcface](baselines/cars/arcface.txt) | [arcface](localization/cars/arcface.txt) |
| cars | arcface | fixed | 80.24 | 80.2484 | 80.1500 | [arcface](baselines/cars/arcface.txt) | [dgml](localization/cars/dgml.txt) |
| cars | contextual | base | 91.91 | 91.9198 | 91.7230 | [contextual](baselines/cars/contextual.txt) | - |
| cars | contextual | joint | 92.31 | 92.3134 | 92.1904 | [contextual](baselines/cars/contextual.txt) | [contextual](localization/cars/contextual.txt) |
| cars | contextual | fixed | 92.06 | 92.0674 | 91.9567 | [contextual](baselines/cars/contextual.txt) | [dgml](localization/cars/dgml.txt) |
| cars | contrastive | base | 77.96 | 77.9609 | 77.8625 | [contrastive](baselines/cars/contrastive.txt) | - |
| cars | contrastive | joint | 78.37 | 78.3790 | 78.2684 | [contrastive](baselines/cars/contrastive.txt) | [contrastive](localization/cars/contrastive.txt) |
| cars | contrastive | fixed | 79.64 | 79.6458 | 79.5597 | [contrastive](baselines/cars/contrastive.txt) | [dgml](localization/cars/dgml.txt) |
| cars | dgml | base | 88.64 | 88.6435 | 88.5552 | [dgml](baselines/cars/dgml.txt) | - |
| cars | dgml | joint | 90.01 | 90.0189 | 89.9180 | [dgml](baselines/cars/dgml.txt) | [dgml](localization/cars/dgml.txt) |
| cars | margin | base | 81.5 | 81.5029 | 81.3922 | [margin](baselines/cars/margin.txt) | - |
| cars | margin | joint | 82.01 | 82.0071 | 81.9087 | [margin](baselines/cars/margin.txt) | [margin](localization/cars/margin.txt) |
| cars | margin | fixed | 83.06 | 83.0648 | 82.9787 | [margin](baselines/cars/margin.txt) | [dgml](localization/cars/dgml.txt) |
| cars | multisimilarity | base | 84.21 | 84.2086 | 84.1225 | [multisimilarity](baselines/cars/multisimilarity.txt) | - |
| cars | multisimilarity | joint | 84.47 | 84.4669 | 84.3931 | [multisimilarity](baselines/cars/multisimilarity.txt) | [multisimilarity](localization/cars/multisimilarity.txt) |
| cars | multisimilarity | fixed | 85.78 | 85.7828 | 85.6598 | [multisimilarity](baselines/cars/multisimilarity.txt) | [dgml](localization/cars/dgml.txt) |
| cars | proxynca | base | 80.7 | 80.7035 | 80.6297 | [proxynca](baselines/cars/proxynca.txt) | - |
| cars | proxynca | joint | 81.0 | 80.9986 | 80.9126 | [proxynca](baselines/cars/proxynca.txt) | [proxynca](localization/cars/proxynca.txt) |
| cars | proxynca | fixed | 82.04 | 82.0440 | 81.9579 | [proxynca](baselines/cars/proxynca.txt) | [dgml](localization/cars/dgml.txt) |
| cars | quadruplet | base | 77.59 | 77.5919 | 77.5181 | [quadruplet](baselines/cars/quadruplet.txt) | - |
| cars | quadruplet | joint | 76.8 | 76.8048 | 76.7802 | [quadruplet](baselines/cars/quadruplet.txt) | [quadruplet](localization/cars/quadruplet.txt) |
| cars | quadruplet | fixed | 78.52 | 78.5266 | 78.4528 | [quadruplet](baselines/cars/quadruplet.txt) | [dgml](localization/cars/dgml.txt) |
| cars | snr | base | 80.87 | 80.8757 | 80.7896 | [snr](baselines/cars/snr.txt) | - |
| cars | snr | joint | 81.25 | 81.2569 | 81.1585 | [snr](baselines/cars/snr.txt) | [snr](localization/cars/snr.txt) |
| cars | snr | fixed | 82.38 | 82.3884 | 82.3269 | [snr](baselines/cars/snr.txt) | [dgml](localization/cars/dgml.txt) |
| cars | softmax | base | 81.99 | 81.9948 | 81.8964 | [softmax](baselines/cars/softmax.txt) | - |
| cars | softmax | joint | 81.3 | 81.3061 | 81.2323 | [softmax](baselines/cars/softmax.txt) | [softmax](localization/cars/softmax.txt) |
| cars | softmax | fixed | 83.7 | 83.7043 | 83.6060 | [softmax](baselines/cars/softmax.txt) | [dgml](localization/cars/dgml.txt) |
| cub | arcface | base | 64.58 | 64.5847 | 64.6016 | [arcface](baselines/cub/arcface.txt) | - |
| cub | arcface | joint | 65.85 | 65.8508 | 65.8170 | [arcface](baselines/cub/arcface.txt) | [arcface](localization/cub/arcface.txt) |
| cub | arcface | fixed | 65.41 | 65.4119 | 65.4119 | [arcface](baselines/cub/arcface.txt) | [dgml](localization/cub/dgml.txt) |
| cub | contextual | base | 74.96 | 74.9662 | 74.9494 | [contextual](baselines/cub/contextual.txt) | - |
| cub | contextual | joint | 76.49 | 76.4855 | 76.2492 | [contextual](baselines/cub/contextual.txt) | [contextual](localization/cub/contextual.txt) |
| cub | contextual | fixed | 76.23 | 76.2323 | 76.1648 | [contextual](baselines/cub/contextual.txt) | [dgml](localization/cub/dgml.txt) |
| cub | contrastive | base | 63.82 | 63.8251 | 63.8420 | [contrastive](baselines/cub/contrastive.txt) | - |
| cub | contrastive | joint | 65.42 | 65.4288 | 65.3612 | [contrastive](baselines/cub/contrastive.txt) | [contrastive](localization/cub/contrastive.txt) |
| cub | contrastive | fixed | 64.97 | 64.9730 | 65.0068 | [contrastive](baselines/cub/contrastive.txt) | [dgml](localization/cub/dgml.txt) |
| cub | dgml | base | 69.95 | 69.9527 | 69.9696 | [dgml](baselines/cub/dgml.txt) | - |
| cub | dgml | joint | 71.4 | 71.4045 | 71.3876 | [dgml](baselines/cub/dgml.txt) | [dgml](localization/cub/dgml.txt) |
| cub | margin | base | 65.16 | 65.1587 | 65.1756 | [margin](baselines/cub/margin.txt) | - |
| cub | margin | joint | 66.61 | 66.6104 | 66.5598 | [margin](baselines/cub/margin.txt) | [margin](localization/cub/margin.txt) |
| cub | margin | fixed | 66.23 | 66.2390 | 66.2221 | [margin](baselines/cub/margin.txt) | [dgml](localization/cub/dgml.txt) |
| cub | multisimilarity | base | 65.58 | 65.5807 | 65.5638 | [multisimilarity](baselines/cub/multisimilarity.txt) | - |
| cub | multisimilarity | joint | 66.29 | 66.2897 | 66.2390 | [multisimilarity](baselines/cub/multisimilarity.txt) | [multisimilarity](localization/cub/multisimilarity.txt) |
| cub | multisimilarity | fixed | 67.09 | 67.0999 | 67.1337 | [multisimilarity](baselines/cub/multisimilarity.txt) | [dgml](localization/cub/dgml.txt) |
| cub | proxynca | base | 63.96 | 63.9602 | 63.9602 | [proxynca](baselines/cub/proxynca.txt) | - |
| cub | proxynca | joint | 66.12 | 66.1209 | 66.0871 | [proxynca](baselines/cub/proxynca.txt) | [proxynca](localization/cub/proxynca.txt) |
| cub | proxynca | fixed | 65.53 | 65.5300 | 65.5638 | [proxynca](baselines/cub/proxynca.txt) | [dgml](localization/cub/dgml.txt) |
| cub | quadruplet | base | 63.28 | 63.2849 | 63.3187 | [quadruplet](baselines/cub/quadruplet.txt) | - |
| cub | quadruplet | joint | 64.44 | 64.4497 | 64.5341 | [quadruplet](baselines/cub/quadruplet.txt) | [quadruplet](localization/cub/quadruplet.txt) |
| cub | quadruplet | fixed | 64.56 | 64.5679 | 64.5679 | [quadruplet](baselines/cub/quadruplet.txt) | [dgml](localization/cub/dgml.txt) |
| cub | snr | base | 65.1 | 65.1080 | 65.0574 | [snr](baselines/cub/snr.txt) | - |
| cub | snr | joint | 65.07 | 65.0743 | 65.0405 | [snr](baselines/cub/snr.txt) | [snr](localization/cub/snr.txt) |
| cub | snr | fixed | 65.31 | 65.3106 | 65.3106 | [snr](baselines/cub/snr.txt) | [dgml](localization/cub/dgml.txt) |
| cub | softmax | base | 63.85 | 63.8589 | 63.8589 | [softmax](baselines/cub/softmax.txt) | - |
| cub | softmax | joint | 65.07 | 65.0743 | 65.0405 | [softmax](baselines/cub/softmax.txt) | [softmax](localization/cub/softmax.txt) |
| cub | softmax | fixed | 64.51 | 64.5172 | 64.5003 | [softmax](baselines/cub/softmax.txt) | [dgml](localization/cub/dgml.txt) |
| inshop | arcface | base | 88.31 | 88.3106 | 88.3106 | [arcface](baselines/inshop/arcface.txt) | - |
| inshop | arcface | joint | 89.63 | 89.6399 | 89.6258 | [arcface](baselines/inshop/arcface.txt) | [arcface](localization/inshop/arcface.txt) |
| inshop | arcface | fixed | 89.65 | 89.6540 | 89.6610 | [arcface](baselines/inshop/arcface.txt) | [dgml](localization/inshop/dgml.txt) |
| inshop | contextual | base | 89.92 | 89.9212 | 89.9212 | [contextual](baselines/inshop/contextual.txt) | - |
| inshop | contextual | joint | 89.23 | 89.2390 | 89.2390 | [contextual](baselines/inshop/contextual.txt) | [contextual](localization/inshop/contextual.txt) |
| inshop | contextual | fixed | 90.6 | 90.6035 | 90.5894 | [contextual](baselines/inshop/contextual.txt) | [dgml](localization/inshop/dgml.txt) |
| inshop | contrastive | base | 84.27 | 84.2735 | 84.2735 | [contrastive](baselines/inshop/contrastive.txt) | - |
| inshop | contrastive | joint | 85.55 | 85.5535 | 85.5535 | [contrastive](baselines/inshop/contrastive.txt) | [contrastive](localization/inshop/contrastive.txt) |
| inshop | contrastive | fixed | 85.33 | 85.3355 | 85.3355 | [contrastive](baselines/inshop/contrastive.txt) | [dgml](localization/inshop/dgml.txt) |
| inshop | dgml | base | 87.06 | 87.0657 | 87.0587 | [dgml](baselines/inshop/dgml.txt) | [dgml](localization/inshop/dgml.txt) |
| inshop | dgml | joint | 89.89 | 89.8931 | 89.9001 | [dgml](baselines/inshop/dgml.txt) | [dgml](localization/inshop/dgml.txt) |
| inshop | margin | base | 89.78 | 89.7876 | 89.7876 | [margin](baselines/inshop/margin.txt) | - |
| inshop | margin | joint | 90.64 | 90.6457 | 90.6316 | [margin](baselines/inshop/margin.txt) | [margin](localization/inshop/margin.txt) |
| inshop | margin | fixed | 90.65 | 90.6527 | 90.6527 | [margin](baselines/inshop/margin.txt) | [dgml](localization/inshop/dgml.txt) |
| inshop | multisimilarity | base | 88.15 | 88.1559 | 88.1559 | [multisimilarity](baselines/inshop/multisimilarity.txt) | - |
| inshop | multisimilarity | joint | 89.26 | 89.2671 | 89.2882 | [multisimilarity](baselines/inshop/multisimilarity.txt) | [multisimilarity](localization/inshop/multisimilarity.txt) |
| inshop | multisimilarity | fixed | 89.82 | 89.8298 | 89.8228 | [multisimilarity](baselines/inshop/multisimilarity.txt) | [dgml](localization/inshop/dgml.txt) |
| inshop | proxynca | base | 86.23 | 86.2358 | 86.2287 | [proxynca](baselines/inshop/proxynca.txt) | - |
| inshop | proxynca | joint | 87.98 | 87.9871 | 87.9871 | [proxynca](baselines/inshop/proxynca.txt) | [proxynca](localization/inshop/proxynca.txt) |
| inshop | proxynca | fixed | 87.5 | 87.5088 | 87.5088 | [proxynca](baselines/inshop/proxynca.txt) | [dgml](localization/inshop/dgml.txt) |
| inshop | quadruplet | base | 88.84 | 88.8451 | 88.8381 | [quadruplet](baselines/inshop/quadruplet.txt) | - |
| inshop | quadruplet | joint | 89.25 | 89.2531 | 89.2601 | [quadruplet](baselines/inshop/quadruplet.txt) | [quadruplet](localization/inshop/quadruplet.txt) |
| inshop | quadruplet | fixed | 89.5 | 89.5063 | 89.5274 | [quadruplet](baselines/inshop/quadruplet.txt) | [dgml](localization/inshop/dgml.txt) |
| inshop | snr | base | 89.07 | 89.0702 | 89.0772 | [snr](baselines/inshop/snr.txt) | - |
| inshop | snr | joint | 90.09 | 90.0971 | 90.0971 | [snr](baselines/inshop/snr.txt) | [snr](localization/inshop/snr.txt) |
| inshop | snr | fixed | 90.13 | 90.1322 | 90.1322 | [snr](baselines/inshop/snr.txt) | [dgml](localization/inshop/dgml.txt) |
| inshop | softmax | base | 81.34 | 81.3476 | 81.3546 | [softmax](baselines/inshop/softmax.txt) | - |
| inshop | softmax | joint | 83.67 | 83.6756 | 83.6967 | [softmax](baselines/inshop/softmax.txt) | [softmax](localization/inshop/softmax.txt) |
| inshop | softmax | fixed | 83.88 | 83.8866 | 83.8866 | [softmax](baselines/inshop/softmax.txt) | [dgml](localization/inshop/dgml.txt) |

## CRNN training

- [crnn/cars_10pct.pt](crnn/cars_10pct.txt) (2025-7-14-19-29-29 train_pro=0.1 batch_size=2)
- [crnn/cars_1pct.pt](crnn/cars_1pct.txt) (2024-8-7-22-38-2)
- [crnn/cars_30pct.pt](crnn/cars_30pct.txt) (2025-7-14-4-22-13 train_pro=0.3)
