import torch
from torch import nn
from torch.nn import functional as F


class CRNN(nn.Module):
    """Learned sampling strides with differentiable four-neighbor interpolation."""

    def __init__(self):
        super().__init__()
        self.delta_h_layer = nn.Linear(1, 1)

    def forward(self, features, boxes):
        h, w = features.shape[-2:]
        xy, sizes = boxes.split(2, dim=1)
        steps = self.delta_h_layer((sizes / sizes.new_tensor([w, h])).unsqueeze(-1))
        y, x = torch.meshgrid(torch.arange(h, device=features.device),
                              torch.arange(w, device=features.device), indexing="ij")
        offsets = torch.stack((x, y), dim=-1)
        grid = xy[:, None, None] + offsets * (steps.squeeze(-1)[:, None, None] + 1e-4)
        grid = grid * 2 / grid.new_tensor([w - 1, h - 1]) - 1
        return F.grid_sample(features, grid, mode="bilinear", padding_mode="border",
                             align_corners=True)
