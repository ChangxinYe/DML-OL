"""Train a standalone retrieval baseline, without a locator or CRNN."""
import argparse

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet50_Weights

from baselines.retrieval import retrieval_model
from training import fit, parse_args


class BaselineEmbedding(nn.Module):
    def __init__(self, method, weights):
        super().__init__()
        self.method = method
        self.retrieval = retrieval_model(method, weights=weights)
        if method == "contextual":
            self.projector = nn.Linear(512, 2048, bias=False)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        for layer in self.retrieval.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
                if self.method == "contextual":
                    layer.requires_grad_(False)
        return self

    def forward(self, images):
        amp = self.method == "contextual" and images.is_cuda
        with torch.autocast(images.device.type, enabled=amp):
            features = self.retrieval(images)
        if self.method == "dgml":
            return features.reshape(len(images), 3, 170)
        embedding = F.normalize(features.float(), dim=1)
        if self.method == "contextual":
            return F.normalize(self.projector(embedding), dim=1)
        return embedding

    def checkpoint(self, args, epoch):
        state = {"method": self.method, "dataset": args.dataset, "epoch": epoch,
                 "cars_split": args.cars_split, "smoke": bool(args.max_batches),
                 "retrieval": self.retrieval.state_dict()}
        if self.method == "contextual":
            state["projector"] = self.projector.state_dict()
        return state


def main():
    args = parse_args(argparse.ArgumentParser(description=__doc__), baseline=True)
    weights = (ResNet50_Weights.IMAGENET1K_V2 if args.method == "contextual"
               else ResNet50_Weights.IMAGENET1K_V1)
    args.initialization = weights.name
    return fit(args, BaselineEmbedding(args.method, weights).to(args.device))


if __name__ == "__main__":
    main()
