"""Analyses recomputed from the saved main-run predictions, without new
inference (Section 4.3 (i)-(iv); Sections 5.3 and 5.4; Tables 4 and 5).

  prior_ratios.csv        each method's prior relative to BC's, for labels absent
                          from vs present in the demonstrations
  prior_only_drop.csv     fully covered tasks: drop one label's held-out
                          predictions from LOOC's prior, test prompts unchanged
  selection_rules.csv     Table 5: always CC / always LOOC / choose by K /
                          choose by coverage / LOOC + CC fill / oracle / BC
  selection_vs_looc.csv   difference of each strategy from always-LOOC, with CIs
  bc_batch_imbalance.csv  Table 4: BC from b test inputs, and under test sets
                          resampled so one label makes up 70% or 90%

Usage:
  python -m analysis.offline_analyses --run_dirs runs/*/8_shots --out_dir results/offline
"""
import argparse
import os

import numpy as np
import pandas as pd

from analysis.common import Run, k_group, macro_f1, predict, bootstrap_mean, class_conditional_prior


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dirs", nargs="+", required=True)
    ap.add_argument("--out_dir", default="results/offline")
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--repeats", type=int, default=10, help="repeats for BC batch and imbalance resampling")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rng = np.random.default_rng(0)

    rec, ratio_rows, drop_rows, batch_rows, imb_rows = [], [], [], [], []
    for rd in a.run_dirs:
        run = Run(rd)
        print("loading", run.model)
        for task in run.tasks:
            d = run.task(task)
            labs, P, gold, K = d["labels"], d["P"], d["gold"], d["K"]
            pr = Run.priors(d)
            present = [l for l in labs if l in set(d["g_looc"])]
            absent = [l for l in labs if l not in present]
            r = {"model": run.model, "task": task, "K": K, "covered": not absent}
            for m, prior in pr.items():
                r[m] = 100 * macro_f1(gold, predict(P, prior, labs))
            # (ii) coverage-aware LOOC: missing labels take CC's (or DCC's) prior, rescaled on present labels
            for base in ["cc", "dcc"]:
                if absent:
                    pi = [labs.index(l) for l in present]; ai = [labs.index(l) for l in absent]
                    q = pr["looc"].copy()
                    q[ai] = pr[base][ai] * pr["looc"][pi].sum() / pr[base][pi].sum()
                    r[f"looc_fill_{base}"] = 100 * macro_f1(gold, predict(P, q, labs))
                else:
                    r[f"looc_fill_{base}"] = r["looc"]
            rec.append(r)

            # prior relative to BC's, absent vs present labels
            if absent:
                nb = pr["bc"] / pr["bc"].sum()
                for m in ["cc", "dcc", "looc"]:
                    nq = pr[m] / pr[m].sum()
                    for j, l in enumerate(labs):
                        ratio_rows.append({"model": run.model, "task": task, "method": m,
                                           "absent": l in absent, "log_ratio": np.log(nq[j] / nb[j])})

            # (i) drop one label from LOOC's prior with the prompts unchanged
            if not absent and len(present) >= 2:
                Q, gq = d["Q_looc"], d["g_looc"]
                for l in present:
                    keep = gq != l
                    q = class_conditional_prior(Q[keep], gq[keep])
                    drop_rows.append({"model": run.model, "task": task, "K": K, "dropped": l,
                                      "delta": 100 * macro_f1(gold, predict(P, q, labs)) - r["looc"]})

            # (iv) BC from b test inputs, applied to all test inputs
            n = len(gold)
            for b in [4, 8, 16, 32, 64]:
                f = [macro_f1(gold, predict(P, P[rng.choice(n, b, replace=False)].mean(0), labs))
                     for _ in range(a.repeats)]
                batch_rows.append({"model": run.model, "task": task, "K": K, "batch": b, "bc": 100 * np.mean(f)})
            # (iv) test sets resampled so the most common label makes up `share` of the inputs
            major = pd.Series(gold).value_counts().index[0]
            i_major, i_rest = np.where(gold == major)[0], np.where(gold != major)[0]
            if len(i_rest):
                for share in [0.5, 0.7, 0.9]:
                    acc = {m: [] for m in ["cc", "dcc", "looc", "bc"]}
                    for _ in range(a.repeats):
                        nm = int(round(share * n))
                        ii = np.r_[rng.choice(i_major, nm), rng.choice(i_rest, n - nm)]
                        Ps, gs = P[ii], gold[ii]
                        for m in ["cc", "dcc", "looc"]:
                            acc[m].append(macro_f1(gs, predict(Ps, pr[m], labs)))
                        acc["bc"].append(macro_f1(gs, predict(Ps, Ps.mean(0), labs)))
                    imb_rows.append({"model": run.model, "task": task, "K": K, "share": share,
                                     **{m: 100 * np.mean(v) for m, v in acc.items()}})

    R = pd.DataFrame(rec); R["g"] = R.K.map(k_group)

    # prior ratios: per task, mean log ratio of absent minus present labels
    PR = pd.DataFrame(ratio_rows)
    pt = PR.groupby(["method", "task", "absent"]).log_ratio.mean().unstack()
    out = []
    for m in ["cc", "dcc", "looc"]:
        n, mu, lo, hi = bootstrap_mean(np.exp(pt.loc[m][True] - pt.loc[m][False]), a.n_boot)
        out.append({"method": m, "n_tasks": n, "absent_vs_present": mu, "ci_low": lo, "ci_high": hi})
    pd.DataFrame(out).to_csv(os.path.join(a.out_dir, "prior_ratios.csv"), index=False)
    print("\nprior weight of absent vs present labels, relative to BC:\n", pd.DataFrame(out).round(2))

    DR = pd.DataFrame(drop_rows); DR["g"] = DR.K.map(k_group)
    out = []
    for g, s in DR.groupby("g"):
        n, mu, lo, hi = bootstrap_mean(s.groupby("task").delta.mean(), a.n_boot)
        out.append({"g": g, "n_tasks": n, "delta": mu, "ci_low": lo, "ci_high": hi})
    pd.DataFrame(out).to_csv(os.path.join(a.out_dir, "prior_only_drop.csv"), index=False)
    print("\nLOOC change when one label is dropped from the prior only:\n", pd.DataFrame(out).round(2))

    # selection strategies; CC vs DCC chosen by leave-one-task-out per model and K group (2 vs >= 3)
    R["gK"] = np.where(R.K == 2, "2", "3+")
    for b in ["cc", "dcc"]:
        s = R.groupby(["model", "gK"])[b].transform("sum"); n = R.groupby(["model", "gK"])[b].transform("count")
        R[f"{b}_loo"] = (s - R[b]) / (n - 1)
    R["base"] = np.where(R.cc_loo >= R.dcc_loo, R.cc, R.dcc)
    R["choose_by_K"] = np.where(R.K == 2, R.looc, R.base)
    R["choose_by_coverage"] = np.where(R.covered, R.looc, R.base)
    R["oracle"] = R[["cc", "dcc", "looc"]].max(axis=1)
    strat = ["cc", "looc", "choose_by_K", "choose_by_coverage", "looc_fill_cc", "looc_fill_dcc", "oracle", "bc"]
    tab = R.groupby("g")[strat].mean(); tab.loc["all"] = R[strat].mean()
    tab.T.round(1).to_csv(os.path.join(a.out_dir, "selection_rules.csv"))
    print("\nTable 5:\n", tab.T.round(1))
    out = []
    for st in ["choose_by_K", "choose_by_coverage", "looc_fill_cc", "looc_fill_dcc", "oracle"]:
        for g, s in [("all", R)] + list(R.groupby("g")):
            n, mu, lo, hi = bootstrap_mean((s[st] - s.looc).groupby(s.task).mean(), a.n_boot)
            out.append({"strategy": st, "g": g, "n_tasks": n, "minus_always_looc": mu, "ci_low": lo, "ci_high": hi})
    pd.DataFrame(out).to_csv(os.path.join(a.out_dir, "selection_vs_looc.csv"), index=False)
    # win / tie / loss against always using LOOC, per task after averaging over models (tie: within 0.5 points)
    out = []
    for st in ["choose_by_coverage", "looc_fill_cc", "looc_fill_dcc"]:
        for g, s in [("all", R)] + list(R.groupby("g")):
            dlt = (s[st] - s.looc).groupby(s.task).mean()
            out.append({"strategy": st, "g": g, "n_tasks": len(dlt), "win": int((dlt > 0.5).sum()),
                        "tie": int((dlt.abs() <= 0.5).sum()), "loss": int((dlt < -0.5).sum())})
    pd.DataFrame(out).to_csv(os.path.join(a.out_dir, "selection_win_tie_loss.csv"), index=False)
    print("\nwin/tie/loss vs always LOOC:\n", pd.DataFrame(out))
    R.to_csv(os.path.join(a.out_dir, "per_task_offline.csv"), index=False)

    # Table 4
    BS = pd.DataFrame(batch_rows); BS["g"] = BS.K.map(k_group)
    t4 = BS.groupby(["batch", "g"]).bc.mean().unstack()
    t4.loc[100] = R.groupby("g").bc.mean()
    IM = pd.DataFrame(imb_rows); IM["g"] = IM.K.map(k_group)
    im = IM.groupby(["share", "g"])[["cc", "dcc", "looc", "bc"]].mean()
    im["best_prompt_only"] = im[["cc", "dcc", "looc"]].max(axis=1)
    with open(os.path.join(a.out_dir, "bc_batch_imbalance.csv"), "w") as f:
        f.write("# BC from b test inputs (Macro-F1)\n"); t4.round(1).to_csv(f)
        f.write("# resampled test sets with the most common label at a given share\n"); im.round(1).to_csv(f)
    print("\nTable 4, batch size:\n", t4.round(1)); print("\nTable 4, imbalance:\n", im.round(1))


if __name__ == "__main__":
    main()
