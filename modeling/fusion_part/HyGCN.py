import torch
import torch.nn as nn
import torch.nn.functional as F


def cosine_similarity_efficient(x):
    x = F.normalize(x, p=2, dim=-1) 
    sim = torch.bmm(x, x.transpose(1, 2))  
    return sim

class MessageAgg(nn.Module):
    def __init__(self, agg_method="mean"):
        super().__init__()
        self.agg_method = agg_method

    def forward(self, X, path):
        path = path.to(X.dtype)
        X = torch.bmm(path, X)
        if self.agg_method == "mean":
            norm_out = 1 / (torch.sum(path, dim=2, keepdim=True) + 1e-6)
            X = norm_out * X
        return X


class HyPConv(nn.Module):
    def __init__(self, c1, c2):
        super().__init__()
        self.fc = nn.Linear(c1, c2)
        self.v2e = MessageAgg(agg_method="mean")
        self.e2v = MessageAgg(agg_method="mean")

    def forward(self, x, H):
        x = self.fc(x) 
        E = self.v2e(x, H.transpose(1, 2))
        x = self.e2v(E, H) 
        return x


class HyperComputeModuleForTokenFeatures(nn.Module):
    def __init__(self, d_model, threshold=1.0, use_cosine=False):
        super().__init__()
        self.threshold = threshold
        self.use_cosine = use_cosine
        self.hgconv = HyPConv(c1=d_model, c2=d_model)
        self.norm = nn.LayerNorm(d_model)
        self.act = nn.GELU()

    def forward(self, x):
        B, N, D = x.shape
        feature = x
        if self.use_cosine:
            sim = cosine_similarity_efficient(feature)
            hg = sim > self.threshold
        else:
            distance = torch.cdist(feature, feature) 
            hg = distance < self.threshold
        hg = hg.float().to(x.device)
        x = self.hgconv(x, hg) + x
        x = self.norm(x)
        x = self.act(x)

        return x