"""DGML: independently mined margin losses and inter-group diversity."""
from itertools import combinations

import torch
from torch import nn
from torch.nn import functional as F

from baselines.losses import MetricLoss


def diversity(groups):
    # Only the diagonal (same image, different attention groups) contributes.
    parts = F.normalize(groups, dim=-1).unbind(1)
    penalties = [F.softplus(50 * ((a * b).sum(-1) - 0.5)).mean()
                 for a, b in combinations(parts, 2)]
    return torch.stack(penalties).sum() / (len(parts) - 1)


class GroupLoss(nn.Module):
    def __init__(self, classes, diversity_weight=0.02):
        super().__init__()
        self.diversity_weight = diversity_weight
        self.margins = nn.ModuleList(MetricLoss("margin", classes) for _ in range(3))

    def forward(self, groups, labels):
        terms = [loss(groups[:, i], labels) for i, loss in enumerate(self.margins)]
        return torch.stack(terms).mean() + self.diversity_weight * diversity(groups)
