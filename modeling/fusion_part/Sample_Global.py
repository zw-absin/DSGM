import torch
import torch.nn as nn
import math

class AttnPool(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.q = nn.Parameter(torch.randn(1, 1, d))
        nn.init.xavier_uniform_(self.q)
        self.scale = d ** -0.5

    def forward(self, x):
        # x: (B, T, d)
        attn = torch.softmax((self.q * self.scale) @ x.transpose(-2, -1), dim=-1)  # (B,1,T)
        return attn @ x  # (B,1,d)


# class MultiWindowAttnPool(nn.Module):
#     def __init__(self, d=512):
#         super().__init__()
#         self.windows = [
#             (0, 64),    
#             (32, 96),   
#             (64, 128),  
#             (0, 128)    
#         ]
#         self.pools = nn.ModuleList([AttnPool(d) for _ in range(len(self.windows))])
#     def forward(self, x):
#         outputs = []
#         for (s, e) in self.windows:
#             seg = x[:, s:e, :]            
#             z = self.pools[len(outputs)](seg).squeeze(1)
#             outputs.append(z)
#         return outputs 

class MultiWindowAttnPool(nn.Module):
    def __init__(self, d=512):
        super().__init__()
        self.windows = [
            (0, 32),    
            (32, 64),   
            (64, 96),  
            (96, 128)    
        ]
        self.pools = nn.ModuleList([AttnPool(d) for _ in range(len(self.windows))])
    def forward(self, x):
        outputs = []
        for (s, e) in self.windows:
            seg = x[:, s:e, :]            
            z = self.pools[len(outputs)](seg).squeeze(1)
            outputs.append(z)
        return outputs 


class TriModalPool(nn.Module):
    def __init__(self, d=512):
        super().__init__()
        self.rgb_pool = MultiWindowAttnPool(d)
        self.ni_pool  = MultiWindowAttnPool(d)
        self.ti_pool  = MultiWindowAttnPool(d)

    def forward(self, rgb, ni, ti):
        rgb_out = self.rgb_pool(rgb) 
        ni_out  = self.ni_pool(ni)
        ti_out  = self.ti_pool(ti)
        fused_output_r = torch.cat(rgb_out, dim=1)
        fused_output_n = torch.cat(ni_out, dim=1)
        fused_output_t = torch.cat(ti_out, dim=1)
        return fused_output_r, fused_output_n, fused_output_t