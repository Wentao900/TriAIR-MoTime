import torch
import torch.nn as nn

from layers.ModalityEncoders import MetaEncoder, NullEmbedding, Projector, gated_modality
from models import WPMixer


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        self.configs = configs
        self.d_model = configs.d_model

        self.backbone = WPMixer.Model(configs)
        self.h_t_pool = nn.AdaptiveAvgPool1d(1)
        self.h_t_proj = nn.Linear(7, self.d_model)

        self.img_proj = Projector(512, self.d_model, dropout=configs.dropout)
        self.txt_proj = Projector(512, self.d_model, dropout=configs.dropout)
        self.meta_enc = MetaEncoder(configs.meta_dim, self.d_model, dropout=configs.dropout)
        self.null_v = NullEmbedding(self.d_model)
        self.null_m = NullEmbedding(self.d_model)

        self.head = nn.Sequential(
            nn.Linear(self.d_model * 3, self.d_model),
            nn.GELU(),
            nn.Dropout(configs.dropout),
            nn.Linear(self.d_model, configs.pred_len),
        )

    def encode_ts(self, x_main):
        y_base = self.backbone(x_main, None, None, None)
        return y_base

    def forward(self, x_ts, y, img_feat, txt_feat, meta_feat, a_v, a_m, **kwargs):
        batch_size = x_ts.size(0)
        x_main = x_ts[..., :1]
        y_base = self.encode_ts(x_main)

        h_t = self.h_t_pool(x_ts.transpose(1, 2)).squeeze(-1)
        h_t = self.h_t_proj(h_t)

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

        h_cat = torch.cat([h_t, h_v, h_m], dim=-1)
        y_fuse = self.head(h_cat).unsqueeze(-1)
        y_hat = 0.5 * y_base + 0.5 * y_fuse

        return {
            "y_hat": y_hat,
            "y_base": y_base,
            "h_t": h_t,
            "h_v": h_v,
            "h_m": h_m,
        }
