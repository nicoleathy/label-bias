"""Main results (Tables 1, 2 and 6; Sections 5.1, 5.2, 5.3 and 5.5).

Reads the ten main runs (k = 8, 279 tasks) and writes to --out_dir:
  per_task.csv            one row per model x task, every method and metric
  table1_all_tasks.csv    Table 1: means over all tasks
  table6_by_k.csv         Table 6: means per K group
  table2_margins.csv      Table 2: LOOC minus the best of Ori., CC, DCC per
                          model x K group x metric, with paired Wilcoxon p and
                          Holm-corrected p over all 90 tests
  pooled_margins.csv      cross-model mean margins with task-bootstrap 95% CIs
                          (also 6-8 and 9+ for Macro-F1), BC's lead over LOOC,
                          and calibration gains over the uncalibrated model
  coverage.csv            share of tasks whose demonstrations contain every label
  coverage_fixed_k.csv    LOOC margin for covered vs uncovered tasks at 3 <= K <= 5
  overprediction.csv      predicted/gold frequency of labels absent from or
                          present in the demonstrations, per method

Usage:
  python -m analysis.main_results --run_dirs runs/*/8_shots --out_dir results/main
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats

from analysis.common import (Run, METHODS, MODEL_ORDER, k_group, macro_f1, rsd, bias_score,
                             predict, bootstrap_mean, holm, tid)

METRICS = ["macro_f1", "rsd", "bias_score"]
HIGHER_IS_BETTER = {"macro_f1": True, "rsd": False, "bias_score": False}


def per_task_rows(run):
    rows, label_rows = [], []
    for task in run.tasks:
        d = run.task(task)
        pr = Run.priors(d)
        covered = set(d["labels"]) <= d["demo_labels"]
        rec = {"model": run.model, "task": task, "tid": tid(task), "K": d["K"],
               "covered": covered, "n_demo_labels": len(d["demo_labels"])}
        for m, prior in pr.items():
            pred = predict(d["P"], prior, d["labels"])
            rec[f"{m}_macro_f1"] = macro_f1(d["gold"], pred)
            rec[f"{m}_rsd"] = rsd(d["gold"], pred)
            if "P_bs" in d:
                C = d["P_bs"] / prior
                rec[f"{m}_bias_score"] = bias_score(d["gold_bs"], C / C.sum(1, keepdims=True))
            if not covered:
                for j, l in enumerate(d["labels"]):
                    share = (d["gold"] == l).mean()
                    if share > 0:
                        label_rows.append({"model": run.model, "task": task, "method": m,
                                           "label_in_demos": l in d["demo_labels"],
                                           "pred_over_gold": (pred == l).mean() / share})
        rows.append(rec)
    return rows, label_rows


def best_baseline(s, metric):
    """Name of the best of Ori., CC, DCC on group means (chosen once per model x group)."""
    means = {m: s[f"{m}_{metric}"].mean() for m in ["ori", "cc", "dcc"]}
    return (max if HIGHER_IS_BETTER[metric] else min)(means, key=means.get)


def margin(s, metric, base):
    d = s[f"looc_{metric}"] - s[f"{base}_{metric}"]
    return 100 * (d if HIGHER_IS_BETTER[metric] else -d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dirs", nargs="+", required=True)
    ap.add_argument("--out_dir", default="results/main")
    ap.add_argument("--n_boot", type=int, default=10000)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    rows, labels = [], []
    for rd in a.run_dirs:
        run = Run(rd)
        print("loading", run.model)
        r, l = per_task_rows(run)
        rows += r; labels += l
    T = pd.DataFrame(rows)
    T["g"] = T.K.map(k_group)
    T["g_fine"] = T.K.map(lambda k: k_group(k, fine=True))
    T.to_csv(os.path.join(a.out_dir, "per_task.csv"), index=False)
    order = [m for m in MODEL_ORDER if m in set(T.model)] + sorted(set(T.model) - set(MODEL_ORDER))
    cols = [f"{m}_{x}" for x in METRICS for m in METHODS]

    # Table 1 and Table 6
    t1 = T.groupby("model")[cols].mean().mul(100).reindex(order).round(1)
    t1.to_csv(os.path.join(a.out_dir, "table1_all_tasks.csv"))
    t6 = T.groupby(["g", "model"])[cols].mean().mul(100).round(1)
    t6.to_csv(os.path.join(a.out_dir, "table6_by_k.csv"))

    # Table 2: margin over the best of Ori., CC, DCC, chosen once per model x group x metric
    out, base = [], {}
    for (model, g), s in T.groupby(["model", "g"]):
        for metric in METRICS:
            b = best_baseline(s, metric)
            base[(model, g, metric)] = b
            d = margin(s, metric, b)
            p = stats.wilcoxon(d).pvalue if (d != 0).any() else 1.0
            out.append({"model": model, "g": g, "metric": metric, "baseline": b,
                        "delta": d.mean(), "p": p, "n_tasks": len(d)})
    t2 = pd.DataFrame(out)
    t2["p_holm"] = holm(t2.p)
    t2["significant"] = t2.p_holm < 0.05
    t2.to_csv(os.path.join(a.out_dir, "table2_margins.csv"), index=False)
    print("\nTable 2 (pp):")
    print(t2.pivot_table(index="model", columns=["metric", "g"], values="delta").reindex(order).round(1))
    print(f"significant after Holm: {t2.significant.sum()} of {len(t2)}")

    # pooled margins: per task, average over models, then bootstrap tasks
    pooled = []
    def add(name, g, per_task):
        n, mu, lo, hi = bootstrap_mean(per_task.values, a.n_boot)
        pooled.append({"quantity": name, "group": g, "n_tasks": n, "mean": mu, "ci_low": lo, "ci_high": hi})

    for metric in METRICS:
        for g, s in T.groupby("g"):
            m = pd.concat([margin(x, metric, base[(model, g, metric)]).rename("m").to_frame().assign(tid=x.tid.values)
                           for model, x in s.groupby("model")])
            add(f"looc_margin_{metric}", g, m.groupby("tid").m.mean())
            if metric == "macro_f1":
                n_better = (t2[(t2.metric == metric) & (t2.g == g)].delta > 0).sum()
                pooled[-1]["models_looc_better"] = n_better
    for gf in ["6-8", "9+"]:
        s = T[T.g_fine == gf]
        m = pd.concat([margin(x, "macro_f1", base[(model, "6+", "macro_f1")]).rename("m").to_frame()
                       .assign(tid=x.tid.values) for model, x in s.groupby("model")])
        add("looc_margin_macro_f1", gf, m.groupby("tid").m.mean())
    for g, s in T.groupby("g"):
        add("bc_minus_looc_macro_f1", g, (100 * (s.bc_macro_f1 - s.looc_macro_f1)).groupby(s.tid).mean())
        best = []
        for model, x in s.groupby("model"):
            b = max(["cc", "dcc", "looc"], key=lambda m: x[f"{m}_macro_f1"].mean())
            best.append(100 * (x[f"{b}_macro_f1"].mean() - x.ori_macro_f1.mean()))
        pooled.append({"quantity": "gain_best_prompt_only_over_ori", "group": g, "mean": np.mean(best)})
        pooled.append({"quantity": "gain_bc_over_ori", "group": g,
                       "mean": 100 * (s.bc_macro_f1 - s.ori_macro_f1).groupby(s.model).mean().mean()})
        cc_better = (s.groupby("model").cc_macro_f1.mean() > s.groupby("model").dcc_macro_f1.mean()).sum()
        pooled.append({"quantity": "models_cc_better_than_dcc", "group": g, "mean": cc_better})
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(os.path.join(a.out_dir, "pooled_margins.csv"), index=False)
    print("\n", pooled.round(2).to_string(index=False))

    # coverage of the fixed demonstration sets
    first = T[T.model == T.model.iloc[0]]
    cov = first.groupby("g_fine").covered.agg(["size", "mean"]).rename(columns={"size": "n_tasks", "mean": "covered"})
    cov.to_csv(os.path.join(a.out_dir, "coverage.csv"))
    print("\ncoverage:\n", cov.round(2))

    # coverage at fixed K: 3 <= K <= 5, same baseline as Table 2
    s = T[T.g == "3-5"].copy()
    s["m"] = [margin(r.to_frame().T, "macro_f1", base[(r.model, "3-5", "macro_f1")]).iloc[0] for _, r in s.iterrows()]
    per_task = s.groupby("tid").agg(m=("m", "mean"), K=("K", "first"), covered=("covered", "first"))
    rng = np.random.default_rng(0)

    def stratified(pt):
        diffs, w = [], []
        for K, x in pt.groupby("K"):
            if x.covered.any() and (~x.covered).any():
                diffs.append(x[x.covered].m.mean() - x[~x.covered].m.mean()); w.append(len(x))
        return np.average(diffs, weights=w)

    boots = []
    cells = {key: x for key, x in per_task.groupby(["K", "covered"])}
    for _ in range(a.n_boot):
        boots.append(stratified(pd.concat([x.sample(len(x), replace=True, random_state=int(rng.integers(1e9)))
                                           for x in cells.values()])))
    fk = pd.DataFrame([{"covered_mean": per_task[per_task.covered].m.mean(),
                        "uncovered_mean": per_task[~per_task.covered].m.mean(),
                        "n_covered": int(per_task.covered.sum()), "n_uncovered": int((~per_task.covered).sum()),
                        "within_K_difference": stratified(per_task),
                        "ci_low": np.percentile(boots, 2.5), "ci_high": np.percentile(boots, 97.5)}])
    fk.to_csv(os.path.join(a.out_dir, "coverage_fixed_k.csv"), index=False)
    print("\ncoverage at fixed K:\n", fk.round(2).to_string(index=False))

    # over-prediction of labels missing from the demonstrations
    L = pd.DataFrame(labels)
    ov = L.groupby(["method", "label_in_demos"]).pred_over_gold.median().unstack()
    ov.columns = ["absent_from_demos", "present_in_demos"]
    ov.to_csv(os.path.join(a.out_dir, "overprediction.csv"))
    print("\npredicted/gold frequency (median):\n", ov.round(2))


if __name__ == "__main__":
    main()
