"""Contextual retrieval architecture. See THIRD_PARTY.md for the original implementation."""
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50


class GeM(nn.Module):
    def forward(self, x):
        return F.adaptive_avg_pool2d(x.clamp_min(1e-6).pow(3), 1).pow(1 / 3)


def contextual_model():
    model = resnet50(weights=None, num_classes=512)
    model.avgpool = GeM()
    return model
