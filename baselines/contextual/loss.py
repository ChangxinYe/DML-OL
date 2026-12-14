"""Hybrid contextual similarity loss for the 224-pixel training setup."""
import torch
from torch import nn
from torch.nn import functional as F


def neighborhood_similarity(scores, eps):
    affinity = -(2 - 2 * scores).clamp_min(0)
    thresholds = affinity.detach().topk(4).values

    def neighbors(k):
        # Hard membership in the forward pass, straight-through slope 10 in backward.
        mask = (affinity + eps >= thresholds[:, k - 1:k]).float()
        return mask + 10 * (affinity - affinity.detach())

    def overlap(mask):
        count = mask.detach().sum(1, keepdim=True).clamp_min(1)
        return (mask @ mask.T) / count

    near = neighbors(4)
    shared = near * (overlap(near) + overlap(1 - near)) / 2
    half = neighbors(2)
    mutual = half * half.T
    pooled = (mutual @ shared) / mutual.sum(1, keepdim=True).clamp_min(1)
    return (pooled + pooled.T) / 2


class HybridLoss(nn.Module):
    def __init__(self, lam, eps):
        super().__init__()
        self.lam = lam
        self.eps = eps

    def forward(self, embeddings, labels):
        x = F.normalize(embeddings)
        scores = x @ x.T
        same = labels[:, None] == labels
        similarity = neighborhood_similarity(scores, self.eps)
        errors = (similarity - same.float()).square()
        context = errors.fill_diagonal_(0).mean()
        pos = (0.75 - scores).relu() * same
        neg = (scores - 0.6).relu() * ~same
        contrast = pos.sum() / (pos > 0).sum().clamp_min(1) + neg.sum() / (neg > 0).sum().clamp_min(1)
        return self.lam * contrast + (1 - self.lam) * context + 0.1 * (scores.mean() - 0.3).square()
