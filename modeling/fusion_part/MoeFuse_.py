import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import defaultdict


class Expert(nn.Module):
    def __init__(self, d, out=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, out),
            nn.GELU(),
            nn.Linear(out, out)
        )
    
    def forward(self, x):
        return self.net(x)


class MoE(nn.Module):
    def __init__(self, d=1536, num_experts=4, top_k=2, out=512,
                 aux_coef=1e-2, noisy_gating=True):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.aux_coef = aux_coef
        self.noisy_gating = noisy_gating

        self.experts = nn.ModuleList([Expert(d, out=out) for _ in range(num_experts)])

        # gate: x -> logits (B, num_experts)
        self.gate = nn.Linear(d, num_experts)

        if noisy_gating:
            self.w_noise = nn.Linear(d, num_experts)
        self.context_proj = nn.Linear(512, num_experts)  

    def _aux_loss(self, gates_top, logits):
        E = logits.size(-1)
        mask = torch.zeros_like(logits)
        top_idx = torch.topk(logits, self.top_k, dim=-1).indices
        mask.scatter_(1, top_idx, 1.0)
        f_i = mask.mean(0)
        P_i = logits.softmax(dim=-1).mean(0)
        return (f_i * P_i).sum() * self.aux_coef

    def forward(self, x, context=None):
        logits = self.gate(x) 
        if context is not None:
            context_bias = self.context_proj(context) 
            logits = logits + context_bias 

        if self.noisy_gating and self.training:
            noise = torch.randn_like(logits) * F.softplus(self.w_noise(x))
            logits = logits + noise
        top_logits, top_idx = torch.topk(logits, self.top_k, dim=-1)
        gates = F.softmax(top_logits, dim=-1) 
        aux_loss = self._aux_loss(gates, logits) if self.training else torch.tensor(0., device=x.device)
        out = torch.zeros(x.size(0), self.experts[0].net[-1].out_features, device=x.device)
        expert_to_batches = defaultdict(list)
        for b in range(x.size(0)):
            for k in range(self.top_k):
                eid = top_idx[b, k].item()
                expert_to_batches[eid].append((b, k))

        for eid, batch_k_list in expert_to_batches.items():
            batches = [item[0] for item in batch_k_list]
            k_indices = [item[1] for item in batch_k_list]

            x_batch = x[batches] 
            g_batch = gates[batches, k_indices]
            y = self.experts[eid](x_batch) 
            y = y * g_batch.unsqueeze(-1) 

            out[batches] += y 

        return out, aux_loss




class MoEFusionNetwork(nn.Module):
    def __init__(self, d=512, num_parts=4, num_experts=4, top_k=2):
        super().__init__()
        self.d = d
        self.num_parts = num_parts
        self.pooler = nn.AdaptiveAvgPool1d(1)
        self.part_moe = MoE(d=3*d, num_experts=num_experts, top_k=top_k, out=d)
        self.global_moe = MoE(d=3*d, num_experts=num_experts, top_k=top_k, out=d)
        self.residual_proj = nn.Linear(d, d)

    def forward(self, rgb_feat, nir_feat, tir_feat):
        B = rgb_feat.size(0)
        device = rgb_feat.device
        rgb_global = rgb_feat[:, 0] 
        nir_global = nir_feat[:, 0]
        tir_global = tir_feat[:, 0]

        rgb_patches = rgb_feat[:, 1:, :]
        nir_patches = nir_feat[:, 1:, :]
        tir_patches = tir_feat[:, 1:, :]

        rgb_parts = rgb_patches.view(B, 4, 32, self.d) 
        nir_parts = nir_patches.view(B, 4, 32, self.d)
        tir_parts = tir_patches.view(B, 4, 32, self.d)
        aux_loss = 0.0
        part_contexts = []
        for i in range(self.num_parts):
            r_feat = self.pooler(rgb_parts[:, i].transpose(-1, -2)).squeeze(-1)
            n_feat = self.pooler(nir_parts[:, i].transpose(-1, -2)).squeeze(-1)
            t_feat = self.pooler(tir_parts[:, i].transpose(-1, -2)).squeeze(-1)
            fused_feat = torch.cat([r_feat, n_feat, t_feat], dim=-1)
            part_out, loss_i = self.part_moe(fused_feat)
            aux_loss += loss_i
            part_contexts.append(part_out)

        global_context = torch.stack(part_contexts, dim=1).mean(dim=1)

        global_fused_input = torch.cat([rgb_global, nir_global, tir_global], dim=-1) 
        enhanced_global, loss_g = self.global_moe(global_fused_input, context=global_context)
        aux_loss += loss_g

        enhanced_proj = self.residual_proj(enhanced_global)
        enhanced_rgb_global = rgb_global + enhanced_proj
        enhanced_nir_global = nir_global + enhanced_proj
        enhanced_tir_global = tir_global + enhanced_proj


        visual = torch.cat([enhanced_rgb_global, enhanced_nir_global, enhanced_tir_global], dim=-1)

        return visual, aux_loss
    




if __name__ == "__main__":
    model = MoEFusionNetwork(d=512, num_parts=4, num_experts=4, top_k=2)
    model.train()

    feat_rgb = torch.randn(64, 129, 512)
    feat_nir = torch.randn(64, 129, 512)
    feat_tir = torch.randn(64, 129, 512)

    visual, aux_loss = model(feat_rgb, feat_nir, feat_tir)
    print("visual shape:", visual.shape)  # (64, 1536)
    print("aux_loss:", aux_loss.item())