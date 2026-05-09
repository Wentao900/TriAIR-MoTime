import torch
import torch.nn as nn
import torch.nn.functional as F


class ReliabilityGate(nn.Module):
    def __init__(self, d_reliability=32):
        super().__init__()
        in_dim = 12
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, d_reliability * 2),
            nn.LayerNorm(d_reliability * 2),
            nn.GELU(),
            nn.Linear(d_reliability * 2, d_reliability),
        )
        self.lambda_head = nn.Linear(d_reliability, 1)
        nn.init.zeros_(self.lambda_head.weight)
        nn.init.constant_(self.lambda_head.bias, -3.0)

    def forward(self, h_v, h_m, a_v, a_m, hist_len, hist_mask, ts_scale, u_i):
        s_vm = F.cosine_similarity(h_v, h_m, dim=-1, eps=1e-8)
        s_vm = s_vm * a_v * a_m

        l_max = hist_mask.size(1)
        rho = hist_len.float() / l_max
        sparsity = ts_scale[:, 3]
        nonzero = ts_scale[:, 4]

        feat = torch.stack([s_vm, a_v, a_m, rho, sparsity, nonzero], dim=-1)
        feat = torch.cat([feat, u_i, ts_scale], dim=-1)

        r_i = self.encoder(feat)
        lam = torch.sigmoid(self.lambda_head(r_i))

        return r_i, lam, {
            "s_vm": s_vm,
            "rho": rho,
            "sparsity": sparsity,
            "u_i": u_i.squeeze(-1),
        }
