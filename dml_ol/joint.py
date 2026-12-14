"""Training-only embedding path through the predicted feature crop."""
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet50_Weights, resnet50

from dml_ol.bboxnn import BBoxNN


class JointEmbedding(nn.Module):
    def __init__(self, crnn, *, pretrained=True):
        super().__init__()
        backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        self.locator = BBoxNN(backbone)
        self.crnn = crnn.requires_grad_(False).eval()
        self.tail = nn.Sequential(backbone.layer4, backbone.avgpool, nn.Flatten(),
                                  nn.Linear(backbone.fc.in_features, 512))
        self.train()

    def train(self, mode=True):
        super().train(mode)
        # Freeze backbone BN statistics, not the affine parameters or the box heads.
        for part in (self.locator.backbone1, self.tail):
            for layer in part.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.eval()
        self.crnn.eval()
        return self

    def forward(self, images):
        features, boxes = self.locator(images)
        cropped = self.crnn(features, boxes)
        return F.normalize(self.tail(cropped), dim=1)
