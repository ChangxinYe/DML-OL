"""Shared model factory and compatibility imports for the released checkpoints."""
from torchvision.models import resnet50

from baselines.contextual.model import GeM, contextual_model
from baselines.dgml.model import DGML, GroupHead


def retrieval_model(method):
    if method == "dgml":
        return DGML()
    if method == "contextual":
        return contextual_model()
    return resnet50(weights=None, num_classes=512)
