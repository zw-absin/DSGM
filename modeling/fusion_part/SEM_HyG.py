import torch
import torch.nn as nn
from torch.nn import functional as F
from .HyGCN import HyperComputeModuleForTokenFeatures


class MultiModalFusionWithHypergraph(nn.Module):
    def __init__(self, d_model=512, threshold=1.0, use_cosine=True):
        super().__init__()
        
        self.d_model = d_model
        self.threshold = threshold
        self.use_cosine = use_cosine
        self.hg_rgb = HyperComputeModuleForTokenFeatures(d_model=self.d_model,
                                                         threshold=self.threshold,
                                                         use_cosine=self.use_cosine)
        self.hg_ni = HyperComputeModuleForTokenFeatures(d_model=self.d_model,
                                                        threshold=self.threshold,
                                                        use_cosine=self.use_cosine)
        self.hg_ti = HyperComputeModuleForTokenFeatures(d_model=self.d_model,
                                                        threshold=self.threshold,
                                                        use_cosine=self.use_cosine)
        self.norm_r = nn.LayerNorm(512)
        self.norm_n = nn.LayerNorm(512)
        self.norm_t = nn.LayerNorm(512)

    def forward(self, RGB_v_feas, NI_v_feas, TI_v_feas,
                      RGB_t_feas, NI_t_feas, TI_t_feas,
                      mask_processed):

        rgb_feas = torch.cat([RGB_v_feas, RGB_t_feas], dim=1)
        ni_feas = torch.cat([NI_v_feas, NI_t_feas], dim=1)
        ti_feas = torch.cat([TI_v_feas, TI_t_feas], dim=1)

        rgb_out = self.hg_rgb(self.norm_r(rgb_feas))
        ni_out = self.hg_ni(self.norm_n(ni_feas))
        ti_out = self.hg_ti(self.norm_t(ti_feas))

        rgb_v_out = rgb_out[:, :128, :] 
        ni_v_out = ni_out[:, :128, :]
        ti_v_out = ti_out[:, :128, :]

        return rgb_v_out, ni_v_out, ti_v_out
