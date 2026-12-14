# Third-party notices

## Implementation references

| Experiment | Original implementation | DML-OL module |
|:--|:--|:--|
| DGML | [XinyiXuXD/DGML-master](https://github.com/XinyiXuXD/DGML-master) | [Attentive grouping](baselines/dgml/model.py), [group loss](baselines/dgml/loss.py) |
| Contextual | [Chris210634/metric-learning-using-contextual-similarity](https://github.com/Chris210634/metric-learning-using-contextual-similarity) | [Retrieval model](baselines/contextual/model.py), [hybrid loss](baselines/contextual/loss.py), [sampler](baselines/contextual/sampler.py) |
| Eight other baselines | [Confusezius/Revisiting_Deep_Metric_Learning_PyTorch](https://github.com/Confusezius/Revisiting_Deep_Metric_Learning_PyTorch) | [Metric objectives](baselines/losses.py) |

Additional references from the original experiments:

- The DGML and Revisiting ResNet50 scripts used [Cadene/pretrained-models.pytorch](https://github.com/Cadene/pretrained-models.pytorch). DML-OL now builds these backbones with torchvision.
- The [Revisiting softmax implementation](https://github.com/Confusezius/Revisiting_Deep_Metric_Learning_PyTorch/blob/master/criteria/softmax.py) credits [azgo14/classification_metric_learning](https://github.com/azgo14/classification_metric_learning).

These references describe the provenance of the experiments. Running DML-OL does not require cloning the upstream repositories.

## Revisiting Deep Metric Learning in PyTorch

The [metric objectives and distance-based mining](baselines/losses.py) and
[class-based sampling](data_loaders/retrieval.py) were adapted from
[Confusezius/Revisiting_Deep_Metric_Learning_PyTorch](https://github.com/Confusezius/Revisiting_Deep_Metric_Learning_PyTorch).
The upstream license is reproduced below.

```text
MIT License

Copyright (c) 2020 Karsten Roth

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
