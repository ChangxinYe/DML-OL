import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet50


class AxisHead(nn.Module):
    """Reduce one spatial axis of a 14 x 14 feature map to obtain 14 logits."""

    def __init__(self, vertical):
        super().__init__()

        def pair(a, b):
            return (a, b) if vertical else (b, a)

        self.model = nn.Sequential(
            nn.Conv2d(1024, 16, pair(7, 1), stride=pair(2, 1), padding=pair(3, 0)),
            nn.BatchNorm2d(16),
            nn.Conv2d(16, 16, pair(3, 1), stride=pair(2, 1), padding=pair(1, 0)),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(pair(4, 1)),
            nn.Conv2d(16, 1, 1),
        )

    def forward(self, features):
        logits = self.model(features).flatten(1)
        extent = logits.sigmoid().sum(dim=1)
        positions = torch.arange(logits.size(1), device=features.device, dtype=torch.float32)
        center = (logits.softmax(dim=1) * positions).sum(dim=1)
        return (center - extent / 2).relu(), extent


class BBoxNN(nn.Module):
    def __init__(self, backbone=None):
        super().__init__()
        if backbone is None:
            backbone = resnet50(weights=None)
        self.backbone1 = nn.Sequential(*list(backbone.children())[:7])
        self.h_nn = AxisHead(True)
        self.w_nn = AxisHead(False)

    def forward(self, images):
        features = self.backbone1(images)
        y, h = self.h_nn(features)
        x, w = self.w_nn(features)
        return features, torch.stack((x, y, w, h), dim=1)


def crop_images(images, boxes):
    """Use the original pixel rounding, edge clipping and antialiased resize at test time."""
    if images.shape[-2:] != (224, 224) or boxes.shape != (len(images), 4):
        raise ValueError("Expected one feature-space box per 224 x 224 image")
    xy, wh = (boxes.float() * 16).chunk(2, dim=1)
    xy = xy.clamp(0, 223)
    wh = torch.minimum(wh, 223 - xy).clamp_min(1)
    pixels = torch.cat([xy, wh], dim=1).round().long().tolist()
    crops = []
    for image, (x, y, w, h) in zip(images, pixels):
        patch = image[:, y:y+h, x:x+w].unsqueeze(0)
        crops.append(F.interpolate(patch, size=(224, 224), mode="bilinear",
                                   align_corners=False, antialias=True))
    return torch.cat(crops)
