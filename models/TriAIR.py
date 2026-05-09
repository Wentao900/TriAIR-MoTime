import torch
import torch.nn as nn

from layers.ModalityEncoders import MetaEncoder, NullEmbedding, Projector, gated_modality
from layers.ReliabilityGate import ReliabilityGate
from layers.ResidualHead import SingleResidualHead
from layers.UncertaintyHead import ReconUncertainty
from models import PatchTST


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.detach_base = bool(getattr(configs, "detach_base", 1))
        self.use_router = bool(getattr(configs, "use_router", 0))
        d = configs.d_model

        self.backbone = PatchTST.Model(configs)
        self.h_t_pool = nn.AdaptiveAvgPool1d(1)
        self.h_t_proj = nn.Linear(configs.enc_in, d)

        self.img_proj = Projector(512, d, dropout=configs.dropout)
        self.txt_proj = Projector(512, d, dropout=configs.dropout)
        self.meta_enc = MetaEncoder(configs.meta_dim, d, dropout=configs.dropout)
        self.null_v = NullEmbedding(d)
        self.null_m = NullEmbedding(d)

        self.uncertainty = ReconUncertainty(d, configs.pred_len)
        self.reliability = ReliabilityGate(d_reliability=configs.d_reliability)
        self.residual_head = SingleResidualHead(d, configs.d_reliability, configs.pred_len, target_dim=1)

        if self.use_router:
            from layers.ExpertRouter import TriAIRRouter
            self.router = TriAIRRouter(d, configs.d_reliability, n_experts=4)

    def encode_ts(self, x_ts, y):
        y_base = self.backbone(x_ts, None, y, None)
        h_t = self.h_t_pool(x_ts.transpose(1, 2)).squeeze(-1)
        h_t = self.h_t_proj(h_t)
        return h_t, y_base

    def forward(self, x_ts, y, hist_mask, img_feat, txt_feat, meta_feat, a_v, a_m, hist_len, ts_scale, **kwargs):
        batch_size = x_ts.size(0)
        h_t, y_base = self.encode_ts(x_ts, y)

        x_recent = x_ts[..., 0][:, -self.configs.pred_len:]
        u_i, _ = self.uncertainty(h_t, x_recent)

        if getattr(self.configs, "use_image", 1):
            h_v_real = self.img_proj(img_feat)
        else:
            h_v_real = torch.zeros_like(h_t)
            a_v = torch.zeros_like(a_v)
        h_v = gated_modality(h_v_real, self.null_v(batch_size), a_v)

        h_txt = self.txt_proj(txt_feat) if getattr(self.configs, "use_text", 1) else torch.zeros_like(h_t)
        h_meta = self.meta_enc(meta_feat) if getattr(self.configs, "use_meta", 1) else torch.zeros_like(h_t)
        h_m_real = h_txt + h_meta
        h_m = gated_modality(h_m_real, self.null_m(batch_size), a_m)

        if getattr(self.configs, "use_reliability", 1):
            r_i, lam, rel_aux = self.reliability(h_v, h_m, a_v, a_m, hist_len, hist_mask, ts_scale, u_i)
        else:
            r_i = torch.zeros(batch_size, self.configs.d_reliability, device=x_ts.device)
            lam = torch.full((batch_size, 1), 0.5, device=x_ts.device)
            rel_aux = {
                "s_vm": torch.zeros(batch_size, device=x_ts.device),
                "rho": torch.zeros(batch_size, device=x_ts.device),
                "sparsity": torch.zeros(batch_size, device=x_ts.device),
                "u_i": u_i.squeeze(-1),
            }

        if getattr(self.configs, "reliability_noise", 0.0) > 0 and self.training:
            r_i = r_i + torch.randn_like(r_i) * self.configs.reliability_noise

        if getattr(self.configs, "force_lambda", -1.0) >= 0:
            lam = torch.full_like(lam, float(self.configs.force_lambda))

        if self.use_router:
            z, pi, route_aux = self.router(h_t, h_v, h_m, r_i)
            residual = self.residual_head(z, h_v, h_m, r_i)
            entropy = route_aux["entropy"]
            load_balance = route_aux["load_balance"]
        else:
            residual = self.residual_head(h_t, h_v, h_m, r_i)
            pi = None
            entropy = torch.tensor(0.0, device=x_ts.device)
            load_balance = torch.tensor(0.0, device=x_ts.device)

        y_base_for_add = y_base.detach() if self.detach_base else y_base
        y_hat = y_base_for_add + lam.unsqueeze(-1) * residual

        return {
            "y_hat": y_hat,
            "y_base": y_base,
            "residual": residual,
            "lam": lam,
            "r_i": r_i,
            "pi": pi,
            "entropy": entropy,
            "load_balance": load_balance,
            "h_t": h_t,
            "h_v": h_v,
            "h_m": h_m,
            **rel_aux,
        }
