"""Objectives used in the eight class-random ResNet50 experiments."""
import torch
from torch import nn
from torch.nn import functional as F


METHODS = ("margin", "proxynca", "multisimilarity", "arcface", "contrastive",
           "snr", "softmax", "quadruplet")


@torch.no_grad()
def mine_pairs(x, same):
    # Inverse density on the unit sphere. The historical miner had no upper cutoff.
    dim = x.shape[1]
    distance = torch.cdist(x, x).clamp(0.5, 2 - 1e-6)
    scores = (2 - dim) * distance.log() - (dim - 3) / 2 * torch.log1p(-distance.square() / 4)
    weights = scores.masked_fill(same, -torch.inf).softmax(1)
    positives = same.clone().fill_diagonal_(False)
    return torch.multinomial(positives.float(), 1).flatten(), torch.multinomial(weights, 1).flatten()


def multi_similarity(x, same):
    similarity = x @ x.T
    positive = same.clone().fill_diagonal_(False)
    low = similarity.masked_fill(~positive, torch.inf).amin(1, keepdim=True)
    high = similarity.masked_fill(same, -torch.inf).amax(1, keepdim=True)
    positive &= similarity - 0.1 < high
    negative = ~same & (similarity + 0.1 > low)
    pos = ((-2 * (similarity - 0.5)).exp() * positive).sum(1).log1p() / 2
    neg = ((40 * (similarity - 0.5)).exp() * negative).sum(1).log1p() / 40
    active = positive.any(1) & negative.any(1)
    return (pos + neg)[active].sum() / active.sum().clamp_min(1)


class MetricLoss(nn.Module):
    def __init__(self, method, classes):
        super().__init__()
        if method not in METHODS:
            raise ValueError(method)
        self.method = method
        if method == "margin":
            self.beta = nn.Parameter(torch.full((classes,), 1.2))
        elif method == "proxynca":
            self.proxies = nn.Parameter(torch.randn(classes, 512) / 8)
        elif method in ("arcface", "softmax"):
            bound = 512 ** -0.5
            self.proxies = nn.Parameter(torch.empty(classes, 512).uniform_(-bound, bound))

    def parameter_groups(self, lr):
        rates = {"margin": 5e-4, "arcface": 5e-4, "softmax": 1e-5, "proxynca": 50 * lr}
        if self.method not in rates:
            return []
        return [{"params": self.parameters(), "lr": rates[self.method]}]

    def forward(self, x, labels):
        if self.method in ("arcface", "softmax", "proxynca"):
            scores = x @ F.normalize(self.proxies).T
            if self.method == "softmax":
                return F.cross_entropy(scores / 0.05, labels)
            target = labels[:, None]
            if self.method == "proxynca":
                # Squared distances between unit vectors scaled by 3, excluding
                # the positive proxy from the partition function.
                logits = 18 * scores
                positive = logits.gather(1, target).flatten()
                negatives = logits.scatter(1, target, -torch.inf)
                return (negatives.logsumexp(1) - positive).mean()
            scores = scores.clamp(1e-10, 1 - 1e-7)
            modified = (scores.gather(1, target).acos() + 0.5).cos()
            return F.cross_entropy(16 * scores.scatter(1, target, modified), labels)

        same = labels[:, None] == labels
        if self.method == "multisimilarity":
            return multi_similarity(x, same)
        positive, negative = mine_pairs(x, same)
        pos, neg = x[positive], x[negative]
        if self.method == "contrastive":
            return (F.pairwise_distance(x, pos) + (1 - F.pairwise_distance(x, neg)).relu()).mean()
        if self.method == "snr":
            ratio = ((x - pos).var(1) - (x - neg).var(1)) / x.var(1).clamp_min(1e-12)
            loss = (ratio + 0.2).relu()
            return loss.sum() / (loss > 0).sum().clamp_min(1)
        if self.method == "quadruplet":
            candidates = negative[:, None] != negative
            # Preserve the original broadcast over all sampled fourth images.
            fourth = torch.multinomial(candidates.float(), 1).flatten()
            d = (x - pos).norm(dim=1) + 0.2
            triplet = (d - (x - neg).norm(dim=1)).relu()
            extra = (d[:, None] - torch.cdist(neg, x[fourth])).relu()
            return triplet.mean() + extra.mean()
        beta = self.beta[labels]
        d_pos = ((x - pos).square().sum(1) + 1e-8).sqrt()
        d_neg = ((x - neg).square().sum(1) + 1e-8).sqrt()
        loss = (d_pos - beta + 0.2).relu() + (beta - d_neg + 0.2).relu()
        return loss.sum() / (loss > 0).sum().clamp_min(1)
