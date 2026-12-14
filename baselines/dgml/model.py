"""DGML retrieval architecture. See THIRD_PARTY.md for the original implementation."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50


class GroupHead(nn.Module):
    """DGML attention pooling with three independently normalized embeddings."""

    def __init__(self):
        super().__init__()
        self.key_conv = nn.Conv2d(2048, 256, 1, bias=False)
        self.val_conv = nn.Conv2d(2048, 170, 1, bias=False)
        self.que_embedding = nn.ModuleList(nn.Conv2d(256, 1, 1, bias=False) for _ in range(3))

    def forward(self, x):
        keys = self.key_conv(x)
        values = self.val_conv(x).flatten(2).transpose(1, 2)
        attention = torch.cat([q(keys).flatten(2) for q in self.que_embedding], dim=1)
        groups = attention.softmax(dim=-1) @ values
        return F.normalize(groups, dim=-1).flatten(1)


class DGML(nn.Module):
    def __init__(self, *, weights=None):
        super().__init__()
        layers = list(resnet50(weights=weights).children())
        self.model = nn.Sequential(nn.Sequential(*layers[:-2]), GroupHead())

    def forward(self, x):
        return self.model(x)
