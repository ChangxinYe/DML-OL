"""Shared model factory and compatibility imports for the released checkpoints."""
from torch import nn
from torchvision.models import resnet50

from baselines.contextual.model import GeM, contextual_model
from baselines.dgml.model import DGML, GroupHead


def retrieval_model(method, *, weights=None):
    if method == "dgml":
        return DGML(weights=weights)
    if method == "contextual":
        return contextual_model(weights=weights)
    model = resnet50(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 512)
    return model
