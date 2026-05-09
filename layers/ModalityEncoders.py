import torch
import torch.nn as nn


class Projector(nn.Module):
    def __init__(self, in_dim, d_model, dropout=0.1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x):
        return self.proj(x)


class NullEmbedding(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.null = nn.Parameter(torch.randn(d_model) * 0.02)

    def forward(self, batch_size):
        return self.null.unsqueeze(0).expand(batch_size, -1)


class MetaEncoder(nn.Module):
    def __init__(self, in_dim, d_model, dropout=0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )

    def forward(self, x):
        return self.mlp(x)


def gated_modality(h_real, null_emb, mask):
    m = mask.unsqueeze(-1)
    return m * h_real + (1.0 - m) * null_emb
