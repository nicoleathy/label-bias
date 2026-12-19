"""Coverage-based selection rule at each demonstration budget (Appendix, budget robustness).

Usage: python -m analysis.selection_robustness --root runs_budget --out_dir results/selection_budget
"""
import argparse, glob, os
import numpy as np, pandas as pd
from analysis.common import Run, macro_f1, predict, bootstrap_mean


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs_budget")
    ap.add_argument("--out_dir", default="results/selection_budget")
    ap.add_argument("--n_boot", type=int, default=10000)
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    rows = []
    for rd in sorted(glob.glob(os.path.join(a.root, "k*", "*", "*_shots"))):
        k = int(os.path.basename(os.path.dirname(os.path.dirname(rd)))[1:]); run = Run(rd)
        for t in run.tasks:
            d = run.task(t); pr = Run.priors(d); labs = d["labels"]; present = set(d["g_looc"])
            r = {"k": k, "model": run.model, "task": t, "covered": all(l in present for l in labs)}
            for m in ["cc", "dcc", "looc"]:
                r[m] = 100 * macro_f1(d["gold"], predict(d["P"], pr[m], labs))
            rows.append(r)
    R = pd.DataFrame(rows)
    # CC vs DCC chosen by leave-one-task-out within each budget and model
    for b in ["cc", "dcc"]:
        s = R.groupby(["k", "model"])[b].transform("sum"); n = R.groupby(["k", "model"])[b].transform("count")
        R[f"{b}_loo"] = (s - R[b]) / (n - 1)
    R["base"] = np.where(R.cc_loo >= R.dcc_loo, R.cc, R.dcc)
    R["rule"] = np.where(R.covered, R.looc, R.base)
    out = []
    for k, s in R.groupby("k"):
        t = s.groupby("task")[["looc", "base", "rule"]].mean()
        row = {"k": k, "coverage": s.covered.mean(), "always_looc": s.looc.mean(),
               "always_cc_or_dcc": s.base.mean(), "rule": s.rule.mean()}
        for ref, name in [("looc", "vs_looc"), ("base", "vs_cc_or_dcc")]:
            dlt = t.rule - t[ref]; n, mu, lo, hi = bootstrap_mean(dlt, a.n_boot)
            row.update({f"{name}": mu, f"{name}_lo": lo, f"{name}_hi": hi, f"{name}_win": int((dlt > .5).sum()),
                        f"{name}_tie": int((dlt.abs() <= .5).sum()), f"{name}_loss": int((dlt < -.5).sum())})
        out.append(row)
    out = pd.DataFrame(out); out.to_csv(os.path.join(a.out_dir, "selection_by_budget.csv"), index=False)
    print(out.round(2).T)


if __name__ == "__main__":
    main()
