import torch
import torch.nn as nn

class GeM(nn.Module):
    def __init__(self, p=3, eps=1e-6, per_channel=False, dim=512):
        super(GeM, self).__init__()
        if per_channel:
            self.p = nn.Parameter(torch.ones(1, 1, dim) * p)
        else:
            self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x, mask=None):
        if mask is not None:
            mask = (~mask).unsqueeze(-1).float()
            x = x * mask 

        x = x.clamp(min=self.eps).pow(self.p)
        if mask is not None:
            denom = mask.sum(dim=1, keepdim=True).clamp(min=self.eps)
            pooled = x.sum(dim=1, keepdim=True) / denom
        else:
            pooled = x.mean(dim=1, keepdim=True)

        return pooled.pow(1.0 / self.p).squeeze(1)  # (B, D)


class MultiGeM(nn.Module):
    def __init__(self, num_pools=5, dim=512, per_channel=False):
        super(MultiGeM, self).__init__()
        self.pools = nn.ModuleList([
            GeM(p=3 + i, dim=dim, per_channel=per_channel)
            for i in range(num_pools)
        ])
    def forward(self, x, mask=None):
        outputs = [pool(x, mask) for pool in self.pools]
        return torch.stack(outputs, dim=1)

