"""Choosing BC without test labels: estimate the batch's majority share from the labels predicted by the
prompt-only rule, and use BC only when it is at most --tau (Appendix, BC balance).

Reads per_task_offline.csv written by offline_analyses.py for the prompt-only rule's choice per task.
Usage: python -m analysis.bc_balance_check --run_dirs runs/*/8_shots --offline results/offline --out_dir results/bc_balance
"""
import argparse, os
import numpy as np, pandas as pd
from analysis.common import Run, macro_f1, predict, k_group


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dirs", nargs="+", required=True)
    ap.add_argument("--offline", default="results/offline")
    ap.add_argument("--out_dir", default="results/bc_balance")
    ap.add_argument("--tau", type=float, nargs="+", default=[0.6, 0.7])
    ap.add_argument("--repeats", type=int, default=10)
    a = ap.parse_args(); os.makedirs(a.out_dir, exist_ok=True)
    off = pd.read_csv(os.path.join(a.offline, "per_task_offline.csv")).set_index(["model", "task"])
    rng = np.random.default_rng(0); rows = []
    for rd in a.run_dirs:
        run = Run(rd)
        for t in run.tasks:
            d = run.task(t); pr = Run.priors(d); labs, P, gold = d["labels"], d["P"], d["gold"]
            o = off.loc[(run.model, t)]
            meth = "looc" if o.covered else ("cc" if o.cc_loo >= o.dcc_loo else "dcc")
            major = pd.Series(gold).value_counts().index[0]
            im, ir = np.where(gold == major)[0], np.where(gold != major)[0]
            if not len(ir):
                continue
            n = len(gold)
            for share in ["original", 0.7, 0.9]:
                for rep in range(1 if share == "original" else a.repeats):
                    if share == "original":
                        ii = np.arange(n)
                    else:
                        nm = int(round(share * n)); ii = np.r_[rng.choice(im, nm), rng.choice(ir, n - nm)]
                    Ps, gs = P[ii], gold[ii]
                    yp = predict(Ps, pr[meth], labs)
                    rows.append({"model": run.model, "task": t, "K": d["K"], "share": str(share), "rep": rep,
                                 "est_majority": pd.Series(yp).value_counts(normalize=True).iloc[0],
                                 "prompt_only_rule": 100 * macro_f1(gs, yp),
                                 "bc": 100 * macro_f1(gs, predict(Ps, Ps.mean(0), labs))})
    R = pd.DataFrame(rows); R["g"] = R.K.map(k_group)
    cols = ["bc", "prompt_only_rule"]
    for tau in a.tau:
        R[f"adaptive_tau{tau}"] = np.where(R.est_majority <= tau, R.bc, R.prompt_only_rule); cols.append(f"adaptive_tau{tau}")
    tab = pd.concat([R.groupby(["share", "g"])[cols].mean(),
                     R.groupby("share")[cols].mean().assign(g="all").set_index("g", append=True)]).sort_index()
    tab.round(1).to_csv(os.path.join(a.out_dir, "bc_balance.csv"))
    print(tab.round(1))


if __name__ == "__main__":
    main()
