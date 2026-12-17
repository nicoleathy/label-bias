"""Controlled label-coverage experiment (Section 5.3, Figure 1).

Expects runs made on the 82 tasks with K >= 3 (see scripts/run_controlled.sh):
  <root>/drop0_s{S}/<model>/8_shots   demonstrations contain every label (where K <= 8)
  <root>/drop1_s{S}/<model>/8_shots   all labels but one
  <root>/random_s{S}/<model>/8_shots  random sample

Writes to --out_dir:
  per_task.csv           Macro-F1 of every method per condition x model x task
  removal_effect.csv     Figure 1: paired change (drop1 minus drop0) per method,
                         per draw and pooled, on tasks with K <= 8
  missing_label_slope.csv  change in Macro-F1 per additional missing label
                         (task x model fixed effects, all conditions)
  margins_by_condition.csv  LOOC minus CC and BC minus LOOC by condition and K group

Usage:
  python -m analysis.controlled_coverage --root runs_coverage --out_dir results/controlled
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from analysis.common import Run, macro_f1, predict, bootstrap_mean

METHODS = ["ori", "cc", "dcc", "looc", "bc"]


def k_group3(K):
    return "3-5" if K <= 5 else ("6-8" if K <= 8 else "9+")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs_coverage")
    ap.add_argument("--out_dir", default="results/controlled")
    ap.add_argument("--n_boot", type=int, default=10000)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    rows = []
    for rd in sorted(glob.glob(os.path.join(a.root, "*", "*", "8_shots"))):
        if not os.path.exists(os.path.join(rd, "full_outputs.pickle")):
            continue
        cond = rd.split(os.sep)[-3]
        run = Run(rd)
        print("loading", cond, run.model)
        for task in run.tasks:
            d = run.task(task)
            r = {"cond": cond, "base": cond.rsplit("_", 1)[0], "draw": cond.rsplit("_", 1)[1],
                 "model": run.model, "task": task, "K": d["K"],
                 "n_absent": max(d["K"] - len(d["demo_labels"]), 0)}
            for m, prior in Run.priors(d).items():
                r[m] = 100 * macro_f1(d["gold"], predict(d["P"], prior, d["labels"]))
            rows.append(r)
    C = pd.DataFrame(rows)
    C["covered"] = C.n_absent == 0
    C["g"] = C.K.map(k_group3)
    C["looc_minus_cc"] = C.looc - C.cc
    C["bc_minus_looc"] = C.bc - C.looc
    C.to_csv(os.path.join(a.out_dir, "per_task.csv"), index=False)
    print(C.groupby("cond").agg(models=("model", "nunique"), covered=("covered", "mean")).round(2))

    # Figure 1: drop1 minus drop0, paired within task x model x draw, tasks with K <= 8
    cols = METHODS + ["looc_minus_cc", "bc_minus_looc"]
    pairs = []
    for draw in sorted(C.draw.unique()):
        A = C[C.cond == f"drop0_{draw}"].set_index(["task", "model"])
        B = C[C.cond == f"drop1_{draw}"].set_index(["task", "model"])
        idx = A.index.intersection(B.index)
        if len(idx) == 0:
            continue
        D = B.loc[idx, cols] - A.loc[idx, cols]
        D["K"] = A.loc[idx, "K"]; D["draw"] = draw
        pairs.append(D.reset_index())
    P = pd.concat(pairs); P = P[P.K <= 8]
    out = []
    for lab, s in [(d, P[P.draw == d]) for d in sorted(P.draw.unique())] + [("pooled", P)]:
        for c in cols:
            n, mu, lo, hi = bootstrap_mean(s.groupby("task")[c].mean(), a.n_boot)
            out.append({"draws": lab, "quantity": c, "n_tasks": n, "mean": mu, "ci_low": lo, "ci_high": hi})
    rem = pd.DataFrame(out)
    rem.to_csv(os.path.join(a.out_dir, "removal_effect.csv"), index=False)
    print("\nchange when one label is removed (pooled):\n", rem[rem.draws == "pooled"].round(2).to_string(index=False))

    # change per additional missing label, task x model fixed effects, K <= 8
    c3 = C[C.K <= 8].copy()
    c3["fe"] = c3.task + "|" + c3.model
    tasks = c3.task.unique(); ti = {t: i for i, t in enumerate(tasks)}; idx = c3.task.map(ti).values
    x = (c3.n_absent - c3.groupby("fe").n_absent.transform("mean")).values
    xx = np.bincount(idx, x ** 2, len(tasks))
    rng = np.random.default_rng(0)
    w = rng.integers(0, len(tasks), (a.n_boot, len(tasks)))
    out = []
    for y in METHODS + ["looc_minus_cc"]:
        yd = (c3[y] - c3.groupby("fe")[y].transform("mean")).values
        xy = np.bincount(idx, x * yd, len(tasks))
        bs = xy[w].sum(1) / xx[w].sum(1)
        out.append({"quantity": y, "slope_per_missing_label": xy.sum() / xx.sum(),
                    "ci_low": np.percentile(bs, 2.5), "ci_high": np.percentile(bs, 97.5)})
    sl = pd.DataFrame(out)
    sl.to_csv(os.path.join(a.out_dir, "missing_label_slope.csv"), index=False)
    print("\nper missing label:\n", sl.round(2).to_string(index=False))

    # margins by condition
    out = []
    for base, s in C.groupby("base"):
        for g, x in s.groupby("g"):
            for q in ["looc_minus_cc", "bc_minus_looc"]:
                n, mu, lo, hi = bootstrap_mean(x.groupby("task")[q].mean(), a.n_boot)
                out.append({"condition": base, "g": g, "quantity": q, "n_tasks": n, "mean": mu,
                            "ci_low": lo, "ci_high": hi, "covered": x.covered.mean()})
    mc = pd.DataFrame(out)
    mc.to_csv(os.path.join(a.out_dir, "margins_by_condition.csv"), index=False)
    print("\n", mc[mc.g == "3-5"].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
