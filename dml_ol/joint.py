"""Training-only embedding path through the predicted feature crop."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet50_Weights, resnet50

from dml_ol.bboxnn import BBoxNN


class JointEmbedding(nn.Module):
    def __init__(self, crnn, *, pretrained=True, retrieval=None, method=None):
        super().__init__()
        self.method = method
        if method == "dgml":
            backbone, head = retrieval.model
            self.tail = nn.Sequential(backbone[7], head)
        elif method == "contextual":
            backbone = retrieval
            self.tail = nn.Sequential(backbone.layer4, backbone.avgpool, nn.Flatten(), backbone.fc)
            self.projector = nn.Linear(512, 2048, bias=False)
        else:
            backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        self.locator = BBoxNN(backbone)
        if method not in ("dgml", "contextual"):
            self.tail = nn.Sequential(backbone.layer4, backbone.avgpool, nn.Flatten(),
                                      nn.Linear(backbone.fc.in_features, 512))
        self.crnn = crnn.requires_grad_(False).eval()
        self.train()

    def train(self, mode=True):
        super().train(mode)
        # Contextual also freezes BN affine parameters. The box heads always train.
        for part in (self.locator.backbone1, self.tail):
            for layer in part.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.eval()
                    if self.method == "contextual":
                        layer.requires_grad_(False)
        self.crnn.eval()
        return self

    def forward(self, images):
        amp = self.method == "contextual" and images.is_cuda
        with torch.autocast(images.device.type, enabled=amp):
            features, boxes = self.locator(images)
        cropped = self.crnn(features.float(), boxes.float())
        with torch.autocast(images.device.type, enabled=amp):
            embedding = self.tail(cropped)
        if self.method == "dgml":
            return embedding.reshape(len(images), 3, 170)
        embedding = F.normalize(embedding.float(), dim=1)
        if self.method == "contextual":
            embedding = F.normalize(self.projector(embedding), dim=1)
        return embedding

    def checkpoint(self, args, epoch):
        return {"dataset": args.dataset, "method": args.method, "epoch": epoch,
                "cars_split": args.cars_split,
                "smoke": bool(args.max_batches) or getattr(args, "initialization_smoke", False),
                "locator": self.locator.state_dict()}
