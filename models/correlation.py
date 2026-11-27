"""Local mean correlation, equivalent to CBMNet's kernel_size=1 CUDA operator.

Offsets are ordered by dy first, then dx. Using views instead of an H*W*C*81
unfold tensor limits memory. This portable implementation needs no extension.
"""
import torch
from torch import nn
from torch.nn import functional as F


class LocalCorrelation(nn.Module):
    def __init__(self, radius=4):
        super().__init__()
        self.radius = radius

    def forward(self, first, second):
        if first.shape != second.shape or first.ndim != 4:
            raise ValueError('Correlation expects equal NCHW tensors')
        h, w = first.shape[-2:]
        r = self.radius
        padded = F.pad(second, (r, r, r, r))
        return torch.cat([
            (first * padded[..., dy:dy+h, dx:dx+w]).mean(1, keepdim=True)
            for dy in range(2*r+1) for dx in range(2*r+1)
        ], dim=1)
