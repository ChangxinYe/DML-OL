# Original figures

## Manuscript

[Stage data](../stages.csv) | [Sensitivity data](../sensitivity.csv)

![Contextual+DML-OL CUB R@1](paper/Different_Epoch/Contextual+DML-OL%20CUB%20R@1.png)
![Contextual+DML-OL Cars R@1](paper/Different_Epoch/Contextual+DML-OL%20Cars%20R@1.png)
![Contextual+DML-OL(DGML) In-Shop R@1](paper/Different_Epoch/Contextual+DML-OL(DGML)%20In-Shop%20R@1.png)
![CUB_BatchSize_R1](paper/hyperparameter/CUB_BatchSize_R1.png)
![CUB_LearningRate_R1](paper/hyperparameter/CUB_LearningRate_R1.png)
![Cars_BatchSize_R1](paper/hyperparameter/Cars_BatchSize_R1.png)
![Cars_LearningRate_R1](paper/hyperparameter/Cars_LearningRate_R1.png)

## Training runs

Original curves for the associated logs. See [training.csv](../training.csv) for checkpoint associations. No curves were reconstructed.

| Run | Training loss | Test recall |
|---|---|---|
| [baselines/cars/arcface](../baselines/cars/arcface.txt) | [Loss](baselines/cars/arcface/Graph_Train_loss.svg) | [Recall](baselines/cars/arcface/Graph_Test_discriminative_e_recall.svg) |
| [baselines/cars/contextual](../baselines/cars/contextual.txt) | [Loss](baselines/cars/contextual/Loss_vs_Epoch.png) | [Recall](baselines/cars/contextual/R1_vs_Epoch.png) |
| [baselines/cars/contrastive](../baselines/cars/contrastive.txt) | [Loss](baselines/cars/contrastive/Graph_Train_loss.svg) | [Recall](baselines/cars/contrastive/Graph_Test_discriminative_e_recall.svg) |
| [baselines/cars/dgml](../baselines/cars/dgml.txt) | [Loss](baselines/cars/dgml/Graph_Train_loss.svg) | [Recall](baselines/cars/dgml/Graph_Test_discriminative_e_recall.svg) |
| [baselines/cars/margin](../baselines/cars/margin.txt) | [Loss](baselines/cars/margin/Graph_Train_loss.svg) | [Recall](baselines/cars/margin/Graph_Test_discriminative_e_recall.svg) |
| [baselines/cars/multisimilarity](../baselines/cars/multisimilarity.txt) | [Loss](baselines/cars/multisimilarity/Graph_Train_loss.svg) | [Recall](baselines/cars/multisimilarity/Graph_Test_discriminative_e_recall.svg) |
| [baselines/cars/proxynca](../baselines/cars/proxynca.txt) | [Loss](baselines/cars/proxynca/Graph_Train_loss.svg) | [Recall](baselines/cars/proxynca/Graph_Test_discriminative_e_recall.svg) |
| [baselines/cars/quadruplet](../baselines/cars/quadruplet.txt) | [Loss](baselines/cars/quadruplet/Graph_Train_loss.svg) | [Recall](baselines/cars/quadruplet/Graph_Test_discriminative_e_recall.svg) |
| [baselines/cars/snr](../baselines/cars/snr.txt) | [Loss](baselines/cars/snr/Graph_Train_loss.svg) | [Recall](baselines/cars/snr/Graph_Test_discriminative_e_recall.svg) |
| [baselines/cars/softmax](../baselines/cars/softmax.txt) | [Loss](baselines/cars/softmax/Graph_Train_loss.svg) | [Recall](baselines/cars/softmax/Graph_Test_discriminative_e_recall.svg) |
| [baselines/cub/arcface](../baselines/cub/arcface.txt) | [Loss](baselines/cub/arcface/Graph_Train_loss.svg) | [Recall](baselines/cub/arcface/Graph_Test_discriminative_e_recall.svg) |
| [baselines/cub/contextual](../baselines/cub/contextual.txt) | [Loss](baselines/cub/contextual/Loss_vs_Epoch.png) | [Recall](baselines/cub/contextual/R1_vs_Epoch.png) |
| [baselines/cub/contrastive](../baselines/cub/contrastive.txt) | [Loss](baselines/cub/contrastive/Graph_Train_loss.svg) | [Recall](baselines/cub/contrastive/Graph_Test_discriminative_e_recall.svg) |
| [baselines/cub/dgml](../baselines/cub/dgml.txt) | [Loss](baselines/cub/dgml/Graph_Train_loss.svg) | [Recall](baselines/cub/dgml/Graph_Test_discriminative_e_recall.svg) |
| [baselines/cub/margin](../baselines/cub/margin.txt) | [Loss](baselines/cub/margin/Graph_Train_loss.svg) | [Recall](baselines/cub/margin/Graph_Test_discriminative_e_recall.svg) |
| [baselines/cub/multisimilarity](../baselines/cub/multisimilarity.txt) | [Loss](baselines/cub/multisimilarity/Graph_Train_loss.svg) | [Recall](baselines/cub/multisimilarity/Graph_Test_discriminative_e_recall.svg) |
| [baselines/cub/proxynca](../baselines/cub/proxynca.txt) | [Loss](baselines/cub/proxynca/Graph_Train_loss.svg) | [Recall](baselines/cub/proxynca/Graph_Test_discriminative_e_recall.svg) |
| [baselines/cub/quadruplet](../baselines/cub/quadruplet.txt) | [Loss](baselines/cub/quadruplet/Graph_Train_loss.svg) | [Recall](baselines/cub/quadruplet/Graph_Test_discriminative_e_recall.svg) |
| [baselines/cub/snr](../baselines/cub/snr.txt) | [Loss](baselines/cub/snr/Graph_Train_loss.svg) | [Recall](baselines/cub/snr/Graph_Test_discriminative_e_recall.svg) |
| [baselines/cub/softmax](../baselines/cub/softmax.txt) | [Loss](baselines/cub/softmax/Graph_Train_loss.svg) | [Recall](baselines/cub/softmax/Graph_Test_discriminative_e_recall.svg) |
| [baselines/inshop/arcface](../baselines/inshop/arcface.txt) | [Loss](baselines/inshop/arcface/Graph_Train_loss.svg) | [Recall](baselines/inshop/arcface/Graph_Test_discriminative_e_recall.svg) |
| [baselines/inshop/contextual](../baselines/inshop/contextual.txt) | [Loss](baselines/inshop/contextual/Loss_vs_Epoch.png) | [Recall](baselines/inshop/contextual/R1_vs_Epoch.png) |
| [baselines/inshop/contrastive](../baselines/inshop/contrastive.txt) | [Loss](baselines/inshop/contrastive/Graph_Train_loss.svg) | [Recall](baselines/inshop/contrastive/Graph_Test_discriminative_e_recall.svg) |
| [baselines/inshop/dgml](../baselines/inshop/dgml.txt) | [Loss](baselines/inshop/dgml/Graph_Train_loss.svg) | [Recall](baselines/inshop/dgml/Graph_Test_e_recall.svg) |
| [baselines/inshop/margin](../baselines/inshop/margin.txt) | [Loss](baselines/inshop/margin/Graph_Train_loss.svg) | [Recall](baselines/inshop/margin/Graph_Test_discriminative_e_recall.svg) |
| [baselines/inshop/multisimilarity](../baselines/inshop/multisimilarity.txt) | [Loss](baselines/inshop/multisimilarity/Graph_Train_loss.svg) | [Recall](baselines/inshop/multisimilarity/Graph_Test_discriminative_e_recall.svg) |
| [baselines/inshop/proxynca](../baselines/inshop/proxynca.txt) | [Loss](baselines/inshop/proxynca/Graph_Train_loss.svg) | [Recall](baselines/inshop/proxynca/Graph_Test_discriminative_e_recall.svg) |
| [baselines/inshop/quadruplet](../baselines/inshop/quadruplet.txt) | [Loss](baselines/inshop/quadruplet/Graph_Train_loss.svg) | [Recall](baselines/inshop/quadruplet/Graph_Test_discriminative_e_recall.svg) |
| [baselines/inshop/snr](../baselines/inshop/snr.txt) | [Loss](baselines/inshop/snr/Graph_Train_loss.svg) | [Recall](baselines/inshop/snr/Graph_Test_discriminative_e_recall.svg) |
| [baselines/inshop/softmax](../baselines/inshop/softmax.txt) | [Loss](baselines/inshop/softmax/Graph_Train_loss.svg) | [Recall](baselines/inshop/softmax/Graph_Test_discriminative_e_recall.svg) |
| [localization/cars/arcface](../localization/cars/arcface.txt) | [Loss](localization/cars/arcface/Graph_Train_loss.svg) | [Recall](localization/cars/arcface/Graph_Test_discriminative_e_recall.svg) |
| [localization/cars/contextual](../localization/cars/contextual.txt) | [Loss](localization/cars/contextual/Loss_vs_Epoch.png) | [Recall](localization/cars/contextual/R1_vs_Epoch.png) |
| [localization/cars/contrastive](../localization/cars/contrastive.txt) | [Loss](localization/cars/contrastive/Graph_Train_loss.svg) | [Recall](localization/cars/contrastive/Graph_Test_discriminative_e_recall.svg) |
| [localization/cars/margin](../localization/cars/margin.txt) | [Loss](localization/cars/margin/Graph_Train_loss.svg) | [Recall](localization/cars/margin/Graph_Test_discriminative_e_recall.svg) |
| [localization/cars/multisimilarity](../localization/cars/multisimilarity.txt) | [Loss](localization/cars/multisimilarity/Graph_Train_loss.svg) | [Recall](localization/cars/multisimilarity/Graph_Test_discriminative_e_recall.svg) |
| [localization/cars/proxynca](../localization/cars/proxynca.txt) | [Loss](localization/cars/proxynca/Graph_Train_loss.svg) | [Recall](localization/cars/proxynca/Graph_Test_discriminative_e_recall.svg) |
| [localization/cars/quadruplet](../localization/cars/quadruplet.txt) | [Loss](localization/cars/quadruplet/Graph_Train_loss.svg) | [Recall](localization/cars/quadruplet/Graph_Test_discriminative_e_recall.svg) |
| [localization/cars/snr](../localization/cars/snr.txt) | [Loss](localization/cars/snr/Graph_Train_loss.svg) | [Recall](localization/cars/snr/Graph_Test_discriminative_e_recall.svg) |
| [localization/cars/softmax](../localization/cars/softmax.txt) | [Loss](localization/cars/softmax/Graph_Train_loss.svg) | [Recall](localization/cars/softmax/Graph_Test_discriminative_e_recall.svg) |
| [localization/cub/arcface](../localization/cub/arcface.txt) | [Loss](localization/cub/arcface/Graph_Train_loss.svg) | [Recall](localization/cub/arcface/Graph_Test_discriminative_e_recall.svg) |
| [localization/cub/contextual](../localization/cub/contextual.txt) | [Loss](localization/cub/contextual/Loss_vs_Epoch.png) | [Recall](localization/cub/contextual/R1_vs_Epoch.png) |
| [localization/cub/contrastive](../localization/cub/contrastive.txt) | [Loss](localization/cub/contrastive/Graph_Train_loss.svg) | [Recall](localization/cub/contrastive/Graph_Test_discriminative_e_recall.svg) |
| [localization/cub/margin](../localization/cub/margin.txt) | [Loss](localization/cub/margin/Graph_Train_loss.svg) | [Recall](localization/cub/margin/Graph_Test_discriminative_e_recall.svg) |
| [localization/cub/multisimilarity](../localization/cub/multisimilarity.txt) | [Loss](localization/cub/multisimilarity/Graph_Train_loss.svg) | [Recall](localization/cub/multisimilarity/Graph_Test_discriminative_e_recall.svg) |
| [localization/cub/proxynca](../localization/cub/proxynca.txt) | [Loss](localization/cub/proxynca/Graph_Train_loss.svg) | [Recall](localization/cub/proxynca/Graph_Test_discriminative_e_recall.svg) |
| [localization/cub/quadruplet](../localization/cub/quadruplet.txt) | [Loss](localization/cub/quadruplet/Graph_Train_loss.svg) | [Recall](localization/cub/quadruplet/Graph_Test_discriminative_e_recall.svg) |
| [localization/cub/snr](../localization/cub/snr.txt) | [Loss](localization/cub/snr/Graph_Train_loss.svg) | [Recall](localization/cub/snr/Graph_Test_discriminative_e_recall.svg) |
| [localization/cub/softmax](../localization/cub/softmax.txt) | [Loss](localization/cub/softmax/Graph_Train_loss.svg) | [Recall](localization/cub/softmax/Graph_Test_discriminative_e_recall.svg) |
| [localization/inshop/arcface](../localization/inshop/arcface.txt) | [Loss](localization/inshop/arcface/Graph_Train_loss.svg) | [Recall](localization/inshop/arcface/Graph_Test_discriminative_e_recall.svg) |
| [localization/inshop/contextual](../localization/inshop/contextual.txt) | [Loss](localization/inshop/contextual/Loss_vs_Epoch.png) | [Recall](localization/inshop/contextual/R1_vs_Epoch.png) |
| [localization/inshop/contrastive](../localization/inshop/contrastive.txt) | [Loss](localization/inshop/contrastive/Graph_Train_loss.svg) | [Recall](localization/inshop/contrastive/Graph_Test_discriminative_e_recall.svg) |
| [localization/inshop/margin](../localization/inshop/margin.txt) | [Loss](localization/inshop/margin/Graph_Train_loss.svg) | [Recall](localization/inshop/margin/Graph_Test_discriminative_e_recall.svg) |
| [localization/inshop/multisimilarity](../localization/inshop/multisimilarity.txt) | [Loss](localization/inshop/multisimilarity/Graph_Train_loss.svg) | [Recall](localization/inshop/multisimilarity/Graph_Test_discriminative_e_recall.svg) |
| [localization/inshop/proxynca](../localization/inshop/proxynca.txt) | [Loss](localization/inshop/proxynca/Graph_Train_loss.svg) | [Recall](localization/inshop/proxynca/Graph_Test_discriminative_e_recall.svg) |
| [localization/inshop/quadruplet](../localization/inshop/quadruplet.txt) | [Loss](localization/inshop/quadruplet/Graph_Train_loss.svg) | [Recall](localization/inshop/quadruplet/Graph_Test_discriminative_e_recall.svg) |
| [localization/inshop/snr](../localization/inshop/snr.txt) | [Loss](localization/inshop/snr/Graph_Train_loss.svg) | [Recall](localization/inshop/snr/Graph_Test_discriminative_e_recall.svg) |
| [localization/inshop/softmax](../localization/inshop/softmax.txt) | [Loss](localization/inshop/softmax/Graph_Train_loss.svg) | [Recall](localization/inshop/softmax/Graph_Test_discriminative_e_recall.svg) |
