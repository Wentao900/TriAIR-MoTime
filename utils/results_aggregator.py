import argparse
import glob
import os

import numpy as np
import pandas as pd


def load_metrics_rows(results_root):
    rows = []
    for metrics_path in glob.glob(os.path.join(results_root, "*", "metrics.npy")):
        setting = os.path.basename(os.path.dirname(metrics_path))
        vals = np.load(metrics_path)
        if vals.shape[0] >= 4:
            mae, mse, wape, smape = vals[:4]
        else:
            continue
        parts = setting.split("_")
        task_name = parts[0] if len(parts) > 0 else ""
        model_id = parts[1] if len(parts) > 1 else ""
        model = parts[2] if len(parts) > 2 else ""
        data = parts[3] if len(parts) > 3 else ""
        rows.append({
            "setting": setting,
            "task_name": task_name,
            "model_id": model_id,
            "model": model,
            "data": data,
            "mae": float(mae),
            "mse": float(mse),
            "wape": float(wape),
            "smape": float(smape),
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results_root", default="results")
    parser.add_argument("--out_csv", default="results/motime_summary.csv")
    parser.add_argument("--out_tex", default="results/motime_mse_table.tex")
    args = parser.parse_args()

    df = load_metrics_rows(args.results_root)
    if df.empty:
        print("No metrics found.")
        return

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    df.to_csv(args.out_csv, index=False)

    pivot = df.pivot_table(index="data", columns="model", values="mse", aggfunc="min")
    with open(args.out_tex, "w", encoding="utf-8") as f:
        f.write(pivot.to_latex(float_format="%.4f"))

    print(f"Saved CSV: {args.out_csv}")
    print(f"Saved TeX: {args.out_tex}")


if __name__ == "__main__":
    main()
