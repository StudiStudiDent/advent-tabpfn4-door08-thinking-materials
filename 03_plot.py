"""
03_plot.py — visualize TabPFN Thinking benefit on materials science regression.

Reads results/benchmark_results.csv and produces:
  results/thinking_benefit_materials.png  — RMSE vs n, two panels (steels + gap)

Also prints a Thinking-benefit table (% improvement over Standard).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RESULTS_DIR = Path(__file__).parent / "results"


def main() -> None:
    csv = RESULTS_DIR / "benchmark_results.csv"
    if not csv.exists():
        print("Run 02_benchmark.py first.")
        return

    df = pd.read_csv(csv)
    df = df[df["rmse"].notna()]
    datasets = df["dataset"].unique()

    colors = {"standard": "#2196F3", "thinking": "#FF9800", "xgboost": "#4CAF50"}
    labels = {
        "standard": "TabPFN-4 Standard",
        "thinking": "TabPFN-4 Thinking",
        "xgboost": "XGBoost",
    }
    titles = {
        "steels": "Steel Yield Strength (MPa)",
        "expt_gap": "Experimental Band Gap (eV)",
    }

    n_panels = len(datasets)
    fig, axes = plt.subplots(1, n_panels, figsize=(7 * n_panels, 5))
    if n_panels == 1:
        axes = [axes]
    fig.suptitle(
        "TabPFN-4 Thinking vs Standard — Materials Science Regression",
        fontsize=13,
    )

    for ax, ds in zip(axes, datasets):
        df_ds = df[df["dataset"] == ds]
        for model in ["standard", "thinking", "xgboost"]:
            df_m = df_ds[df_ds["model"] == model]
            if df_m.empty:
                continue
            agg = df_m.groupby("n")["rmse"].agg(["mean", "std"]).reset_index()
            ax.plot(
                agg["n"], agg["mean"],
                marker="o", color=colors[model], label=labels[model], linewidth=2,
            )
            ax.fill_between(
                agg["n"],
                agg["mean"] - agg["std"],
                agg["mean"] + agg["std"],
                alpha=0.15, color=colors[model],
            )

        ax.set_title(titles.get(ds, ds))
        ax.set_xlabel("Training size n")
        ax.set_ylabel("RMSE (lower = better)")
        ax.legend()
        ax.set_xscale("log")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    out = RESULTS_DIR / "thinking_benefit_materials.png"
    plt.savefig(out, dpi=150, bbox_inches="tight")
    print(f"Saved: {out}")

    # Thinking-benefit table
    print("\n=== Thinking Benefit = (RMSE_standard - RMSE_thinking) / RMSE_standard × 100 ===")
    print(f"{'dataset':14s}  {'n':>6s}  {'Standard RMSE':>14s}  {'Thinking RMSE':>14s}  {'benefit':>8s}")
    print("-" * 70)
    for ds in datasets:
        df_ds = df[df["dataset"] == ds]
        for n in sorted(df_ds["n"].unique()):
            df_n = df_ds[df_ds["n"] == n]
            std_rmse = df_n[df_n["model"] == "standard"]["rmse"].mean()
            thi_rmse = df_n[df_n["model"] == "thinking"]["rmse"].mean()
            if np.isnan(std_rmse) or np.isnan(thi_rmse):
                continue
            benefit = (std_rmse - thi_rmse) / std_rmse * 100
            print(f"{ds:14s}  {n:6d}  {std_rmse:14.4f}  {thi_rmse:14.4f}  {benefit:+8.1f}%")


if __name__ == "__main__":
    main()
