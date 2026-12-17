"""Demonstration-budget sweep (Section 5.4, Table 3, Figure 2).

Expects nested runs on the 82 tasks with K >= 3 (see scripts/run_budget.sh):
  <root>/k4/<model>/4_shots, <root>/k8/<model>/8_shots, <root>/k16/<model>/16_shots

Writes to --out_dir:
  per_task.csv              Macro-F1 of every method per k x model x task
  table3_by_k.csv           Table 3: mean Macro-F1 per method and k, and coverage
  by_k_and_group.csv        means per k and K group (crossover at 6 <= K <= 8)
  gain_by_labels_added.csv  Figure 2: change from k=4 to k=16 by number of missing
                            labels the extra demonstrations add, every method
  gain_by_coverage.csv      k=4 to k=8: tasks that become covered, stay covered,
                            or stay uncovered

Usage:
  python -m analysis.budget_sweep --root runs_budget --out_dir results/budget
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd

from analysis.common import Run, macro_f1, predict, bootstrap_mean

METHODS = ["ori", "cc", "dcc", "looc", "bc"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs_budget")
    ap.add_argument("--out_dir", default="results/budget")
    ap.add_argument("--n_boot", type=int, default=10000)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    rows = []
    for rd in sorted(glob.glob(os.path.join(a.root, "k*", "*", "*_shots"))):
        if not os.path.exists(os.path.join(rd, "full_outputs.pickle")):
            continue
        k = int(rd.split(os.sep)[-3][1:])
        run = Run(rd)
        print("loading k =", k, run.model)
        for task in run.tasks:
            d = run.task(task)
            r = {"k": k, "model": run.model, "task": task, "K": d["K"],
                 "n_absent": max(d["K"] - len(d["demo_labels"]), 0)}
            for m, prior in Run.priors(d).items():
                r[m] = 100 * macro_f1(d["gold"], predict(d["P"], prior, d["labels"]))
            rows.append(r)
    B = pd.DataFrame(rows)
    B["covered"] = B.n_absent == 0
    B["g"] = B.K.map(lambda K: "3-5" if K <= 5 else ("6-8" if K <= 8 else "9+"))
    B.to_csv(os.path.join(a.out_dir, "per_task.csv"), index=False)

    t3 = B.groupby("k")[METHODS].mean().T
    cov = B[B.model == B.model.iloc[0]].groupby(["g", "k"]).covered.mean().unstack().mul(100)
    with open(os.path.join(a.out_dir, "table3_by_k.csv"), "w") as f:
        t3.round(1).to_csv(f); f.write("# % of tasks with every label in the demonstrations\n"); cov.round(0).to_csv(f)
    print("\nTable 3:\n", t3.round(1)); print("\ncoverage (%):\n", cov.round(0))
    B.groupby(["k", "g"])[METHODS].mean().round(1).to_csv(os.path.join(a.out_dir, "by_k_and_group.csv"))

    W = B.pivot_table(index=["task", "model"], columns="k", values=METHODS + ["n_absent", "covered"], aggfunc="first")

    # Figure 2: k=4 -> k=16 by number of missing labels added (3 = 3 or more)
    added = (W[("n_absent", 4)] - W[("n_absent", 16)]).clip(upper=3)
    out = []
    for n_added in sorted(added.unique()):
        msk = added == n_added
        for m in METHODS:
            n, mu, lo, hi = bootstrap_mean((W[(m, 16)] - W[(m, 4)])[msk].groupby("task").mean(), a.n_boot)
            out.append({"labels_added": int(n_added), "method": m, "n_tasks": n, "mean": mu, "ci_low": lo, "ci_high": hi})
    fig2 = pd.DataFrame(out)
    fig2.to_csv(os.path.join(a.out_dir, "gain_by_labels_added.csv"), index=False)
    print("\nk=4 -> 16 by labels added:\n", fig2.pivot(index="labels_added", columns="method", values="mean").round(1))

    # k=4 -> k=8 by coverage status
    c4, c8 = W[("covered", 4)].astype(bool), W[("covered", 8)].astype(bool)
    status = np.select([~c4 & c8, c4 & c8, ~c4 & ~c8], ["became covered", "covered at both", "uncovered at both"], "lost")
    out = []
    for st in ["became covered", "covered at both", "uncovered at both"]:
        msk = status == st
        for m in ["looc", "cc"]:
            n, mu, lo, hi = bootstrap_mean((W[(m, 8)] - W[(m, 4)])[msk].groupby("task").mean(), a.n_boot)
            out.append({"status": st, "method": m, "n_tasks": n, "mean": mu, "ci_low": lo, "ci_high": hi})
    pd.DataFrame(out).to_csv(os.path.join(a.out_dir, "gain_by_coverage.csv"), index=False)
    print("\nk=4 -> 8 by coverage status:\n", pd.DataFrame(out).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
