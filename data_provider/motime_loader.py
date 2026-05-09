from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from utils.motime_preprocessing import (
    compute_scale_features,
    left_pad,
    log1p_transform,
    make_hist_mask,
    standardize,
    time_features_basic,
)


MODALITY_TABLE = {
    "PixelRec": {"image": True, "text": True, "meta": True},
    "Tianchi": {"image": True, "text": True, "meta": False},
    "TaobaoFashion": {"image": True, "text": False, "meta": False},
    "AmazonReview": {"image": False, "text": True, "meta": True},
    "MovieLens": {"image": False, "text": True, "meta": True},
    "News": {"image": False, "text": True, "meta": True},
    "WikiPeople": {"image": False, "text": True, "meta": True},
    "VISUELLE": {"image": True, "text": True, "meta": True},
}


class MoTimeDataset(Dataset):
    def __init__(self, args, root_path, flag="train", **kwargs):
        self.args = args
        self.dataset = args.motime_subset
        self.flag = flag
        self.root_path = Path(root_path)
        self.feat_root = Path(args.feat_root)
        self.modality = MODALITY_TABLE.get(self.dataset, {"image": False, "text": False, "meta": True})

        self.seq_len = args.seq_len
        self.pred_len = args.pred_len
        self.label_len = args.label_len

        ts_path = self.root_path / self.dataset / "ts.csv"
        self.df_ts = pd.read_csv(ts_path, parse_dates=["date"])
        self.df_ts["item_id"] = self.df_ts["item_id"].astype(str)
        self.item_series = {
            iid: grp.sort_values("date").reset_index(drop=True)
            for iid, grp in self.df_ts.groupby("item_id")
        }
        self.item_ids = sorted(self.item_series.keys())

        all_dates = np.sort(self.df_ts["date"].unique())
        n_dates = len(all_dates)
        train_end_idx = int(n_dates * 0.7)
        val_end_idx = train_end_idx + int(n_dates * 0.1)
        train_end_idx = min(max(train_end_idx, 1), n_dates - 2)
        val_end_idx = min(max(val_end_idx, train_end_idx + 1), n_dates - 1)
        self.train_end_date = all_dates[train_end_idx]
        self.val_end_date = all_dates[val_end_idx]

        self.stats = self._compute_train_stats()
        self.meta_dim = self._build_meta_features()
        self.windows = self._build_windows()

        self._img_h5 = None
        self._txt_h5 = None
        self._img_idx = None
        self._txt_idx = None

    def _compute_train_stats(self):
        train_df = self.df_ts[self.df_ts["date"] < self.train_end_date]
        vals = log1p_transform(train_df["value"].values.astype(np.float32))
        mu = float(vals.mean()) if vals.size > 0 else 0.0
        sigma = float(vals.std()) if vals.size > 0 else 1.0
        return {"mu": mu, "sigma": sigma + 1e-6}

    def _build_windows(self):
        windows = []
        for iid, series in self.item_series.items():
            dates = series["date"].values
            n = len(dates)
            if n <= self.pred_len + 1:
                continue

            if self.flag == "train":
                start = self.seq_len
                end = np.searchsorted(dates, self.train_end_date)
            elif self.flag == "val":
                start = max(self.seq_len, np.searchsorted(dates, self.train_end_date))
                end = np.searchsorted(dates, self.val_end_date)
            else:
                start = max(self.seq_len, np.searchsorted(dates, self.val_end_date))
                end = n

            for t_cut in range(start, max(start, end - self.pred_len)):
                hist_len = min(self.seq_len, t_cut)
                windows.append((iid, t_cut, hist_len))
        return windows

    def _build_meta_features(self):
        meta_path = self.root_path / self.dataset / "meta.csv"
        if not meta_path.exists() or not self.modality["meta"]:
            self.meta_dict = {iid: np.zeros(8, dtype=np.float32) for iid in self.item_ids}
            return 8

        df = pd.read_csv(meta_path)
        df["item_id"] = df["item_id"].astype(str)

        cat_cols = [c for c in ["category", "brand"] if c in df.columns]
        num_cols = [c for c in ["price", "rating", "popularity"] if c in df.columns]

        for c in cat_cols:
            df[f"{c}_hash"] = df[c].astype(str).apply(lambda x: hash(x) % 1000).astype(np.float32)
        if num_cols:
            normed = (df[num_cols] - df[num_cols].mean()) / (df[num_cols].std() + 1e-6)
            df[num_cols] = normed.fillna(0.0)

        feat_cols = [f"{c}_hash" for c in cat_cols] + num_cols
        while len(feat_cols) < 8:
            pad_col = f"_pad_{len(feat_cols)}"
            df[pad_col] = 0.0
            feat_cols.append(pad_col)

        self.meta_dict = {
            row["item_id"]: row[feat_cols].values.astype(np.float32)
            for _, row in df.iterrows()
        }
        for iid in self.item_ids:
            if iid not in self.meta_dict:
                self.meta_dict[iid] = np.zeros(len(feat_cols), dtype=np.float32)
        return len(feat_cols)

    def _open_h5(self):
        if self.modality["image"] and self._img_h5 is None:
            img_path = self.feat_root / f"{self.dataset}_image.h5"
            if img_path.exists():
                self._img_h5 = h5py.File(img_path, "r")
                ids = [x.decode() if isinstance(x, bytes) else str(x) for x in self._img_h5["item_id"][:]]
                self._img_idx = {iid: i for i, iid in enumerate(ids)}

        if self.modality["text"] and self._txt_h5 is None:
            txt_path = self.feat_root / f"{self.dataset}_text.h5"
            if txt_path.exists():
                self._txt_h5 = h5py.File(txt_path, "r")
                ids = [x.decode() if isinstance(x, bytes) else str(x) for x in self._txt_h5["item_id"][:]]
                self._txt_idx = {iid: i for i, iid in enumerate(ids)}

    def _get_img_feat(self, iid):
        if not self.modality["image"]:
            return np.zeros(512, dtype=np.float32), 0
        self._open_h5()
        if self._img_h5 is None:
            return np.zeros(512, dtype=np.float32), 0
        idx = self._img_idx.get(iid)
        if idx is None:
            return np.zeros(512, dtype=np.float32), 0
        valid = int(self._img_h5["valid"][idx])
        if valid == 0:
            return np.zeros(512, dtype=np.float32), 0
        return self._img_h5["feat"][idx].astype(np.float32), 1

    def _get_txt_feat(self, iid):
        if not self.modality["text"]:
            return np.zeros(512, dtype=np.float32), 0
        self._open_h5()
        if self._txt_h5 is None:
            return np.zeros(512, dtype=np.float32), 0
        idx = self._txt_idx.get(iid)
        if idx is None:
            return np.zeros(512, dtype=np.float32), 0
        valid = int(self._txt_h5["valid"][idx])
        if valid == 0:
            return np.zeros(512, dtype=np.float32), 0
        return self._txt_h5["feat"][idx].astype(np.float32), 1

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, index):
        iid, t_cut, hist_len = self.windows[index]
        series = self.item_series[iid]
        values = series["value"].values.astype(np.float32)
        dates = series["date"].values

        v_log = log1p_transform(values)
        v_std = standardize(v_log, self.stats["mu"], self.stats["sigma"])

        x_hist = v_std[max(0, t_cut - hist_len):t_cut]
        y = v_std[t_cut:t_cut + self.pred_len]

        x_pad = left_pad(x_hist[:, None], self.seq_len, pad_value=0.0)
        hist_mask = make_hist_mask(min(hist_len, self.seq_len), self.seq_len)

        date_window = dates[max(0, t_cut - hist_len):t_cut]
        if len(date_window) == 0:
            date_window = np.array([dates[0]] * self.seq_len)
        if len(date_window) < self.seq_len:
            pad = np.array([date_window[0]] * (self.seq_len - len(date_window)))
            date_window = np.concatenate([pad, date_window])
        tf = time_features_basic(date_window)

        x_ts = np.concatenate([x_pad, tf], axis=-1).astype(np.float32)
        ts_scale = compute_scale_features(x_pad.squeeze(-1), hist_mask)

        img_feat, a_v = self._get_img_feat(iid)
        txt_feat, a_m_text = self._get_txt_feat(iid)
        meta_feat = self.meta_dict.get(iid, np.zeros(self.meta_dim, dtype=np.float32))
        a_m = max(a_m_text, int(self.modality["meta"]))

        return {
            "x_ts": torch.from_numpy(x_ts).float(),
            "y": torch.from_numpy(y[:, None]).float(),
            "hist_mask": torch.from_numpy(hist_mask).float(),
            "hist_len": torch.tensor(hist_len, dtype=torch.long),
            "img_feat": torch.from_numpy(img_feat).float(),
            "txt_feat": torch.from_numpy(txt_feat).float(),
            "meta_feat": torch.from_numpy(meta_feat).float(),
            "a_v": torch.tensor(a_v, dtype=torch.float32),
            "a_m": torch.tensor(a_m, dtype=torch.float32),
            "ts_scale": torch.from_numpy(ts_scale).float(),
            "item_id": iid,
            "t_cut": int(t_cut),
        }


def collate_motime(batch):
    out = {}
    for k in batch[0].keys():
        if k == "item_id":
            out[k] = [b[k] for b in batch]
        elif k == "t_cut":
            out[k] = torch.tensor([b[k] for b in batch], dtype=torch.long)
        else:
            out[k] = torch.stack([b[k] for b in batch], dim=0)
    return out
