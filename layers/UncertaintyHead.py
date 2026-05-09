import torch
import torch.nn as nn


class ReconUncertainty(nn.Module):
    def __init__(self, d_model, recon_len):
        super().__init__()
        self.recon_len = recon_len
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, recon_len),
        )

    def forward(self, h_t, x_recent):
        x_hat = self.decoder(h_t)
        err = (x_recent - x_hat) ** 2
        u = err.mean(dim=-1, keepdim=True).sqrt()
        return u.detach(), x_hat
