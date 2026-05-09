import torch
import torch.nn as nn


class SingleResidualHead(nn.Module):
    def __init__(self, d_model, d_reliability, pred_len, target_dim=1):
        super().__init__()
        in_dim = 3 * d_model + d_reliability
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, pred_len * target_dim),
        )
        self.pred_len = pred_len
        self.target_dim = target_dim
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, h_t, h_v, h_m, r_i):
        x = torch.cat([h_t, h_v, h_m, r_i], dim=-1)
        out = self.mlp(x)
        return out.view(-1, self.pred_len, self.target_dim)
