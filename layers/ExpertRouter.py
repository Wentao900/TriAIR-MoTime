import torch
import torch.nn as nn
import torch.nn.functional as F


class TrendExpert(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, h_t):
        return self.net(h_t)


class SeasonalExpert(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, h_t):
        return self.net(h_t)


class LocalExpert(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.conv = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, h_t):
        x = h_t.unsqueeze(-1).expand(-1, -1, 3)
        z = self.conv(x).mean(dim=-1)
        return self.proj(z)


class ResidualExpert(nn.Module):
    def __init__(self, d_model, d_reliability):
        super().__init__()
        in_dim = 3 * d_model + d_reliability
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, h_t, h_v, h_m, r_i):
        return self.net(torch.cat([h_t, h_v, h_m, r_i], dim=-1))


class TriAIRRouter(nn.Module):
    def __init__(self, d_model, d_reliability, n_experts=4):
        super().__init__()
        self.n_experts = n_experts
        self.gate = nn.Linear(3 * d_model + d_reliability, n_experts)
        self.experts = nn.ModuleList([
            TrendExpert(d_model),
            SeasonalExpert(d_model),
            LocalExpert(d_model),
            ResidualExpert(d_model, d_reliability),
        ])
        self.log_temp = nn.Parameter(torch.zeros(1))

    def forward(self, h_t, h_v, h_m, r_i):
        q = torch.cat([h_t, h_v, h_m, r_i], dim=-1)
        temp = self.log_temp.exp().clamp(min=0.1, max=10.0)
        logits = self.gate(q) / temp
        pi = F.softmax(logits, dim=-1)

        z_list = [
            self.experts[0](h_t),
            self.experts[1](h_t),
            self.experts[2](h_t),
            self.experts[3](h_t, h_v, h_m, r_i),
        ]
        z_stack = torch.stack(z_list, dim=1)
        z = (pi.unsqueeze(-1) * z_stack).sum(dim=1)

        eps = 1e-8
        entropy = -(pi * pi.clamp(min=eps).log()).sum(-1).mean()
        load = pi.mean(dim=0)
        importance = pi.sum(dim=0)
        load_balance = self.n_experts * (load * importance / pi.size(0)).sum()

        return z, pi, {
            "entropy": entropy,
            "load_balance": load_balance,
        }
