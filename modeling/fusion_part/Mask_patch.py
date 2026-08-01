import torch
import torch.nn as nn
import torch.nn.functional as F

class AttentionMask(nn.Module):
    def __init__(self, dim, num_heads=12, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim, bias=qkv_bias)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x, mask):
        B, N, C = x.shape
        if x.shape[1] != mask.shape[1]:
            scale = x.shape[1] // mask.shape[1]
            mask = mask.repeat(1, scale, 1)
        x = x * mask
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]  # make torchscript happy (cannot use tensor as tuple)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        mask = mask.unsqueeze(1).repeat(1, self.num_heads, 1, 1)
        mask_ = mask @ mask.transpose(-2, -1)
        attn = attn.masked_fill(mask_ == 0, float(-65504.0))
        attn = attn.softmax(dim=-1) * mask
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)
        return x
    
class MlpMasked(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0., qkv_bias=False):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features, bias=qkv_bias)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features, bias=qkv_bias)
        self.drop = nn.Dropout(drop)

    def forward(self, x, mask):
        if x.shape[1] != mask.shape[1]:
            scale = x.shape[1] // mask.shape[1]
            mask = mask.repeat(1, scale, 1)
        x = x * mask
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x
    
class SpatialMaskedModalityInteraction(nn.Module):
    def __init__(self, d_model=512, num_parts=4, mask_threshold=0.5, cross=3, fg_0=0.7):
        super().__init__()
        self.num_parts = num_parts
        self.mask_threshold = mask_threshold
        self.d_model = d_model
        self.cross = cross
        self.fg = fg_0
        self.PatchPooling = nn.MaxPool2d(kernel_size=16, stride=16)

        if self.cross == 3:
            self.attn_ = nn.ModuleList([
                AttentionMask(dim=d_model, num_heads=8)
                for _ in range(num_parts)
            ])

        elif self.cross == 1: 
            self.attn = nn.ModuleList([
                AttentionMask(dim=d_model, num_heads=8)
                for _ in range(num_parts)
            ])


    def forward(self, rgb_v_out, ni_v_out, ti_v_out, RGB_v_global, NI_v_global, TI_v_global, mask_processed):
        B, N, D = rgb_v_out.shape
        assert N == 128, "token 数量必须为 128"

        mask = mask_processed[:, 0]  
        mask = self.PatchPooling(mask) 
        mask = mask.view(B, -1)  

        tokens_per_part = N // self.num_parts
        part_indices = []

        for i in range(self.num_parts):
            start_idx = i * tokens_per_part
            end_idx = start_idx + tokens_per_part
            part_indices.append((start_idx, end_idx))

        fused_parts_r = []
        fused_parts_n = []
        fused_parts_t = []
        fused_global_r = []
        fused_global_n = []
        fused_global_t = []

        if self.cross == 3:
            for i, (start, end) in enumerate(part_indices):
                rgb_part = rgb_v_out[:, start:end] 
                ni_part = ni_v_out[:, start:end]
                ti_part = ti_v_out[:, start:end]

                part_mask = mask[:, start:end].unsqueeze(-1) 
                rgb_with_global = torch.cat([RGB_v_global.unsqueeze(1).expand(B, -1, -1), rgb_part], dim=1)  
                part_mask_with_global = torch.cat([torch.ones(B, 1, 1, device=part_mask.device), part_mask], dim=1) 

                fused_local = torch.cat([rgb_with_global, ni_part, ti_part], dim=1)
                part_mask_with_global_ = torch.cat([part_mask_with_global, part_mask, part_mask], dim=1)

                fused_output = self.attn_[i](fused_local, part_mask_with_global_)  
                rgb_out, ni_out, ti_out = torch.chunk(fused_output[:, 1:], 3, dim=1)

                rgb_global_new = rgb_out[:, 0]
                fused_parts_r.append(rgb_out)
                fused_global_r.append(rgb_global_new)

                ni_global_new = ni_out[:, 0]
                fused_parts_n.append(ni_out)
                fused_global_n.append(ni_global_new)

                # TI 模态同理
                ti_global_new = ti_out[:, 0]
                fused_parts_t.append(ti_out)
                fused_global_t.append(ti_global_new)
        elif self.cross == 1: 
            for i, (start, end) in enumerate(part_indices):
                rgb_part = rgb_v_out[:, start:end]
                ni_part = ni_v_out[:, start:end]
                ti_part = ti_v_out[:, start:end]

                part_mask = mask[:, start:end].unsqueeze(-1) 
                rgb_with_global = torch.cat([RGB_v_global.unsqueeze(1).expand(B, -1, -1), rgb_part], dim=1) 
                part_mask_with_global = torch.cat([torch.ones(B, 1, 1, device=part_mask.device), part_mask], dim=1)

                rgb_out = self.attn[i](rgb_with_global, part_mask_with_global)
                rgb_global_new = rgb_out[:, 0]
                rgb_part_new = rgb_out[:, 1:]
                fused_parts_r.append(rgb_part_new)
                fused_global_r.append(rgb_global_new)

                # NI 模态同理
                ni_with_global = torch.cat([NI_v_global.unsqueeze(1).expand(B, -1, -1), ni_part], dim=1)
                ni_out = self.attn[i](ni_with_global, part_mask_with_global)
                ni_global_new = ni_out[:, 0]
                ni_part_new = ni_out[:, 1:]
                fused_parts_n.append(ni_part_new)
                fused_global_n.append(ni_global_new)

                # TI 模态同理
                ti_with_global = torch.cat([TI_v_global.unsqueeze(1).expand(B, -1, -1), ti_part], dim=1)
                ti_out = self.attn[i](ti_with_global, part_mask_with_global)
                ti_global_new = ti_out[:, 0]
                ti_part_new = ti_out[:, 1:]
                fused_parts_t.append(ti_part_new)
                fused_global_t.append(ti_global_new)

        fused_output_r = torch.cat(fused_parts_r, dim=1)
        fused_output_n = torch.cat(fused_parts_n, dim=1)
        fused_output_t = torch.cat(fused_parts_t, dim=1)
        return fused_output_r, fused_output_n, fused_output_t, fused_global_r, fused_global_n, fused_global_t