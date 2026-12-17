"""Figures 1 and 2 from the CSVs written by controlled_coverage.py and budget_sweep.py.

Usage:
  python -m analysis.make_figures --controlled results/controlled --budget results/budget --out_dir results/figures
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

LOOC_COLOUR, OTHER_COLOUR = "#C0392B", "0.5"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 400, "savefig.bbox": "tight",
})


def figure1(path_csv, out_png):
    s = pd.read_csv(path_csv)
    s = s[s.draws == "pooled"].set_index("quantity")
    methods = [("ori", "Ori."), ("cc", "CC"), ("dcc", "DCC"), ("bc", "BC"), ("looc", "LOOC")]
    fig, ax = plt.subplots(figsize=(3.1, 2.4))
    ax.axvspan(-0.45, 3.45, color="0.93", lw=0, zorder=0)
    for i, (m, _) in enumerate(methods):
        mu, lo, hi = s.loc[m, "mean"], s.loc[m, "ci_low"], s.loc[m, "ci_high"]
        c, ms, lw = (LOOC_COLOUR, 5, 1.2) if m == "looc" else (OTHER_COLOUR, 3.5, 1.0)
        ax.errorbar(i, mu, yerr=[[mu - lo], [hi - mu]], fmt="o", color=c, ms=ms, capsize=0, lw=lw, zorder=3)
    ax.axhline(0, color="0.6", lw=0.6, zorder=1)
    ax.text(1.5, 1.18, "Other methods", ha="center", color="0.4", fontsize=7)
    ax.set_xticks(range(len(methods))); ax.set_xticklabels([l for _, l in methods]); ax.set_xlim(-0.5, 4.5)
    ax.set_ylim(-2.4, 1.4)
    ax.set_ylabel("Δ Macro-F1 (points)")
    ax.set_xlabel(f"{int(s.loc['looc', 'n_tasks'])} tasks × 4 models × 2 draws")
    fig.savefig(out_png); plt.close(fig)


def figure2(path_csv, out_png):
    r = pd.read_csv(path_csv)
    P = r.pivot(index="labels_added", columns="method", values="mean")
    x = P.index.values
    others = P[["ori", "cc", "dcc", "bc"]]
    L = r[r.method == "looc"].sort_values("labels_added")
    fig, ax = plt.subplots(figsize=(3.1, 2.4))
    ax.fill_between(x, others.min(axis=1), others.max(axis=1), color="0.85", lw=0, zorder=1)
    ax.plot(x, others.mean(axis=1), color=OTHER_COLOUR, lw=1.2, marker="o", ms=3.5, zorder=2)
    ax.errorbar(x, L["mean"], yerr=[L["mean"] - L.ci_low, L.ci_high - L["mean"]], fmt="o-",
                color=LOOC_COLOUR, ms=5, lw=1.8, elinewidth=1.2, capsize=0, zorder=3)
    ax.axhline(0, color="0.6", lw=0.6, zorder=0)
    ax.text(x[-1] + 0.12, L["mean"].values[-1], "LOOC", color=LOOC_COLOUR, va="center", fontsize=8)
    ax.text(x[-1] + 0.12, others.mean(axis=1).values[-1], "Other\nmethods", color="0.4", va="center",
            fontsize=7, linespacing=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{'3+' if v == 3 else v}\nn={n}" for v, n in zip(x, L.n_tasks.values)])
    ax.set_xlim(-0.3, 3.75)
    ax.set_xlabel("Missing labels added by going from $k$=4 to $k$=16")
    ax.set_ylabel("Δ Macro-F1 (points)")
    fig.savefig(out_png); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--controlled", default="results/controlled")
    ap.add_argument("--budget", default="results/budget")
    ap.add_argument("--out_dir", default="results/figures")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    figure1(os.path.join(a.controlled, "removal_effect.csv"), os.path.join(a.out_dir, "fig_coverage_removal.png"))
    figure2(os.path.join(a.budget, "gain_by_labels_added.csv"), os.path.join(a.out_dir, "fig_coverage_budget.png"))
    print("saved figures to", a.out_dir)
