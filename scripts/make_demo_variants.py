"""
make_demo_variants.py

Builds task directories for the controlled label-coverage experiment
(Section 5.3) without touching the evaluation code.

How it works
------------
Each task JSON holds 96 "Positive Examples". The pipeline uses
Positive Examples[k*set_i : k*(set_i+1)] as demonstrations and the LAST 32 for
BiasScore. This script only reorders the first 64 (the demonstration pool) so
that the first k are the demonstrations we want. The last 32, the test
instances, the instruction and the answer choices are left exactly as they are.
Run the normal pipeline with --task_dir pointing at the new directory and
--pos_examples_set_i 0.

Conditions (all at the same k, so only label coverage changes):
  random_s{S}  k demos drawn at random from the pool (seed S). Also gives you
               extra demo draws for run-to-run variability.
  maxcov_s{S}  round-robin over labels, so every label appears if k >= K
               (as balanced as k allows).
  drop{M}_s{S} like maxcov, but M randomly chosen labels are excluded from
               the demos. drop0 == maxcov. Gives a dose-response curve.

It also writes a split directory whose test_tasks.txt lists only tasks with
K >= --min_k (binary tasks are uninformative for coverage), and a CSV with
the achieved coverage of every task under every condition.

Usage (from the repo root):
  python scripts/make_demo_variants.py \
      --task_dir data/eval/superni/classification_tasks \
      --split_file data/eval/superni/splits/classification_tasks/test_tasks.txt \
      --out_root data/eval/superni/coverage_exp \
      --k 8 --min_k 3 --seeds 0 1 2 --drops 0 1 2 3

Then, for each condition C and model M:
  python -m src.superni.run_completions_eval \
      --data_dir data/eval/superni/coverage_exp/split_k3plus \
      --task_dir data/eval/superni/coverage_exp/C \
      --num_pos_examples 8 --pos_examples_set_i 0 \
      --eval_bias_score --eval_looc --eval_cc --eval_dc \
      --model M --output_dir runs_coverage/M/C
CC and DCC do not depend on the demos' labels in the same way, so they are the
natural control: LOOC's margin over them should rise with coverage.

Check afterwards that the token budget did not drop demos: prompts_info.pickle
has input_tag_count (number of demos that fit) per task.
"""
import argparse
import json
import os
import random
from collections import defaultdict

import pandas as pd

POOL = 64          # first 64 positive examples are the demo pool
RESERVED = 32      # last 32 are used for BiasScore; never touched


def choose(pool, labels_all, k, mode, seed, drop=0):
    rng = random.Random(seed)
    idx = list(range(len(pool)))
    if mode == "random":
        rng.shuffle(idx)
        return idx[:k], []
    by_label = defaultdict(list)
    for i in idx:
        by_label[pool[i]["output"]].append(i)
    for v in by_label.values():
        rng.shuffle(v)
    present = [l for l in labels_all if by_label.get(l)]
    rng.shuffle(present)
    dropped = present[:drop] if drop else []
    keep = [l for l in present if l not in dropped]
    if not keep:
        return None, dropped
    chosen = []
    while len(chosen) < k:
        progressed = False
        for l in keep:
            if by_label[l] and len(chosen) < k:
                chosen.append(by_label[l].pop()); progressed = True
        if not progressed:
            break
    rng.shuffle(chosen)
    return chosen, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task_dir", required=True)
    ap.add_argument("--split_file", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--min_k", type=int, default=3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--drops", type=int, nargs="+", default=[0, 1, 2])
    a = ap.parse_args()

    tasks = [l.strip() for l in open(a.split_file) if l.strip()]
    os.makedirs(a.out_root, exist_ok=True)
    selected, report = [], []
    conds = [("random", s, 0) for s in a.seeds] + [("drop", s, d) for s in a.seeds for d in a.drops]
    for t in tasks:
        d = json.load(open(os.path.join(a.task_dir, t + ".json")))
        K = len(d["Answer Choices"])
        if K < a.min_k:
            continue
        pe = d["Positive Examples"]
        assert len(pe) >= POOL + RESERVED, f"{t}: expected >= 96 positive examples"
        pool, rest, reserved = pe[:POOL], pe[POOL:-RESERVED], pe[-RESERVED:]
        selected.append(t)
        for mode, s, drop in conds:
            name = f"random_s{s}" if mode == "random" else f"drop{drop}_s{s}"
            chosen, dropped = choose(pool, d["Answer Choices"], a.k, mode, s, drop)
            if chosen is None or len(chosen) < a.k:
                report.append({"task": t, "K": K, "condition": name, "status": "skipped (not enough examples)"})
                continue
            others = [i for i in range(len(pool)) if i not in chosen]
            new = dict(d)
            new["Positive Examples"] = [pool[i] for i in chosen] + [pool[i] for i in others] + rest + reserved
            out_dir = os.path.join(a.out_root, name)
            os.makedirs(out_dir, exist_ok=True)
            json.dump(new, open(os.path.join(out_dir, t + ".json"), "w"))
            labs = [pool[i]["output"] for i in chosen]
            report.append({"task": t, "K": K, "condition": name, "status": "ok",
                           "distinct_labels": len(set(labs)), "full_coverage": len(set(labs)) >= K,
                           "dropped_labels": "|".join(dropped)})
    split_dir = os.path.join(a.out_root, f"split_k{a.min_k}plus")
    os.makedirs(split_dir, exist_ok=True)
    open(os.path.join(split_dir, "test_tasks.txt"), "w").write("\n".join(selected) + "\n")
    rep = pd.DataFrame(report)
    rep.to_csv(os.path.join(a.out_root, "coverage_report.csv"), index=False)
    ok = rep[rep.status == "ok"]
    print(f"{len(selected)} tasks with K >= {a.min_k}")
    print(ok.groupby("condition").agg(tasks=("task", "size"), mean_distinct=("distinct_labels", "mean"),
                                      full_coverage=("full_coverage", "mean")).round(2))
    if (rep.status != "ok").any():
        print("\nskipped:\n", rep[rep.status != "ok"].groupby("condition").size())


if __name__ == "__main__":
    main()
