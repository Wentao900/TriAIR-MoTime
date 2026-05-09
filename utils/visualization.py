import matplotlib.pyplot as plt
import numpy as np


def plot_routing_distribution(pi_all, hist_lens, a_v_all, a_m_all, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    buckets = [(0, 7), (8, 28), (29, 56), (57, 112)]
    means = []
    labels = []
    for lo, hi in buckets:
        mask = (hist_lens >= lo) & (hist_lens <= hi)
        if mask.sum() > 0:
            means.append(pi_all[mask].mean(axis=0))
            labels.append(f"{lo}-{hi}")
    means = np.stack(means) if len(means) > 0 else np.zeros((1, 4))

    bottom = np.zeros(len(labels) if len(labels) > 0 else 1)
    for i, name in enumerate(["Trend", "Seasonal", "Local", "Residual"]):
        vals = means[:, i] if len(labels) > 0 else np.zeros(1)
        axes[0].bar(range(len(vals)), vals, bottom=bottom, label=name)
        bottom = bottom + vals
    axes[0].set_xticks(range(len(labels) if len(labels) > 0 else 1))
    axes[0].set_xticklabels(labels if len(labels) > 0 else ["none"])
    axes[0].set_title("Routing by history length")
    axes[0].legend()

    groups = [
        ("both", (a_v_all > 0) & (a_m_all > 0)),
        ("img_only", (a_v_all > 0) & (a_m_all == 0)),
        ("text_only", (a_v_all == 0) & (a_m_all > 0)),
        ("none", (a_v_all == 0) & (a_m_all == 0)),
    ]

    means2 = []
    labels2 = []
    for name, mask in groups:
        if mask.sum() > 0:
            means2.append(pi_all[mask].mean(axis=0))
            labels2.append(name)
    means2 = np.stack(means2) if len(means2) > 0 else np.zeros((1, 4))

    bottom = np.zeros(len(labels2) if len(labels2) > 0 else 1)
    for i, name in enumerate(["Trend", "Seasonal", "Local", "Residual"]):
        vals = means2[:, i] if len(labels2) > 0 else np.zeros(1)
        axes[1].bar(range(len(vals)), vals, bottom=bottom, label=name)
        bottom = bottom + vals
    axes[1].set_xticks(range(len(labels2) if len(labels2) > 0 else 1))
    axes[1].set_xticklabels(labels2 if len(labels2) > 0 else ["none"])
    axes[1].set_title("Routing by modality availability")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
