"""CBMNet local mean correlation. Offset channel = dy * (2r+1) + dx."""
from contextlib import nullcontext
import torch
from torch import nn
from torch.nn import functional as F


class LocalCorrelation(nn.Module):
    """The mode is a computation choice; it adds no parameters to state_dict."""
    def __init__(self, radius=4):
        super().__init__()
        self.radius = radius
        self.mode = 'orig'  # train_model selects row/full only for the flow stage
        self.trace = False
        self.last_mode = None
        self.modes_seen = set()

    def forward(self, first, second):
        if first.shape != second.shape or first.ndim != 4:
            raise ValueError('Correlation expects equal NCHW tensors')
        r = self.radius
        size = 2*r + 1
        mode = self.mode
        if mode not in ('orig', 'row', 'full'):
            raise ValueError('Unsupported correlation mode: ' + mode)
        if not self.training or not torch.is_grad_enabled() or first.dtype != second.dtype:
            mode = 'orig'
        # Bound one product tensor, not all live tensors or backward workspace.
        row_bytes = first.numel() * size * first.element_size()
        if mode == 'full' and row_bytes * size > 256*1024**2:
            mode = 'row'
        if mode == 'row' and row_bytes > 128*1024**2:
            mode = 'orig'
        self.last_mode = mode
        self.modes_seen.add(mode)
        scope = torch.profiler.record_function('flow/corr_' + mode) if self.trace else nullcontext()
        with scope:
            h, w = first.shape[-2:]
            padded = F.pad(second, (r, r, r, r))
            if mode == 'full':
                # Shared-storage [B,C,dy,dx,H,W]. Only the product is materialized here.
                grid = padded.unfold(2, h, 1).unfold(3, w, 1)
                return (first[:, :, None, None] * grid).mean(1).flatten(1, 2)
            if mode == 'row':
                windows = padded.unfold(3, w, 1)
                anchor = first.unsqueeze(3)
                rows = []
                for dy in range(size):
                    block = (anchor * windows[:, :, dy:dy+h]).mean(dim=1)
                    rows.append(block.transpose(1, 2))
                return torch.cat(rows, dim=1)
            return torch.cat([
                (first * padded[..., dy:dy+h, dx:dx+w]).mean(1, keepdim=True)
                for dy in range(size) for dx in range(size)
            ], dim=1)
