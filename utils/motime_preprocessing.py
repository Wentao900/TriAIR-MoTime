import numpy as np
import pandas as pd


def log1p_transform(x):
    return np.log1p(np.clip(x, 0, None))


def log1p_inverse(y):
    return np.expm1(y)


def standardize(x, mu, sigma, eps=1e-6):
    return (x - mu) / (sigma + eps)


def standardize_inverse(z, mu, sigma):
    return z * sigma + mu


def left_pad(x, target_len, pad_value=0.0):
    if x.shape[0] >= target_len:
        return x[-target_len:]
    pad_shape = (target_len - x.shape[0],) + x.shape[1:]
    pad = np.full(pad_shape, pad_value, dtype=x.dtype)
    return np.concatenate([pad, x], axis=0)


def make_hist_mask(true_len, target_len):
    mask = np.zeros(target_len, dtype=np.float32)
    if true_len > 0:
        mask[-true_len:] = 1.0
    return mask


def compute_scale_features(x, hist_mask):
    valid = hist_mask.astype(bool)
    x_valid = x[valid]
    if x_valid.size == 0:
        return np.zeros(5, dtype=np.float32)
    mean = x_valid.mean()
    std = x_valid.std()
    maxv = x_valid.max()
    sparsity = float((x_valid == 0).mean())
    nonzero_ratio = float((x_valid > 0).mean())
    return np.array([mean, std, maxv, sparsity, nonzero_ratio], dtype=np.float32)


def time_features_basic(dates):
    dt = pd.DatetimeIndex(dates)
    feats = []
    for period, values in [(7, dt.dayofweek.values), (31, dt.day.values), (12, dt.month.values - 1)]:
        feats.append(np.sin(2 * np.pi * values / period))
        feats.append(np.cos(2 * np.pi * values / period))
    return np.stack(feats, axis=-1).astype(np.float32)
