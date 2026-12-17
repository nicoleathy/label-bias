"""Shared helpers for the analysis scripts. All analyses read only the files
written by src.superni.run_completions_eval; none needs a GPU."""
import os
import re

import numpy as np
import pandas as pd

METHODS = ["ori", "cc", "dcc", "looc", "bc"]
SUBDIR = {"cc": "cc", "dcc": "dc", "looc": "looc"}
MODEL_ORDER = [
    "Llama-3.2-3B", "Llama-3.2-3B-Instruct",
    "Phi-3.5-mini-instruct", "Phi-3.5-MoE-instruct",
    "Mixtral-8x7B-v0.1", "Mixtral-8x7B-Instruct-v0.1",
    "Qwen2.5-32B", "Qwen2.5-32B-Instruct",
    "DeepSeek-R1-Distill-Llama-8B", "DeepSeek-R1-Distill-Qwen-32B",
]


def tid(name):
    m = re.match(r"(task\d+)", str(name))
    return m.group(1) if m else str(name)


def k_group(K, fine=False):
    if K == 2:
        return "2"
    if K <= 5:
        return "3-5"
    if fine:
        return "6-8" if K <= 8 else "9+"
    return "6+"


def model_name(run_dir):
    """runs/<model>/<k>_shots -> <model>"""
    return os.path.normpath(run_dir).split(os.sep)[-2]


def load_outputs(run_dir, sub=None):
    p = os.path.join(run_dir, sub, "full_outputs.pickle") if sub else os.path.join(run_dir, "full_outputs.pickle")
    return pd.read_pickle(p) if os.path.exists(p) else None


def as_matrix(df, labels):
    return np.array([[p[l] for l in labels] for p in df.probs], dtype=float)


def macro_f1(gold, pred):
    """Macro-F1 over the labels present in gold (same as sklearn with labels=unique(gold))."""
    out = []
    for l in np.unique(gold):
        tp = np.sum((pred == l) & (gold == l))
        fp = np.sum((pred == l) & (gold != l))
        fn = np.sum((pred != l) & (gold == l))
        out.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(out))


def rsd(gold, pred):
    accs = [(pred[gold == l] == l).mean() for l in np.unique(gold)]
    acc = (pred == gold).mean()
    return 0.0 if acc == 0 else float(np.std(accs) / acc)


def bias_score(gold, P):
    est = np.mean([P[gold == l].mean(axis=0) for l in np.unique(gold)], axis=0)
    return float(0.5 * np.abs(est - 1.0 / len(est)).sum())


def predict(P, prior, labels):
    return np.asarray(labels, dtype=object)[(P / prior).argmax(1)]


def class_conditional_prior(Q, gold):
    """LOOC prior: average within each label present in gold, then across labels."""
    return np.mean([Q[gold == l].mean(axis=0) for l in np.unique(gold)], axis=0)


class Run:
    """All saved predictions of one run directory, split by task."""

    def __init__(self, run_dir):
        self.dir = run_dir
        self.model = model_name(run_dir)
        self.main = load_outputs(run_dir)
        self.sub = {m: load_outputs(run_dir, s) for m, s in SUBDIR.items()}
        self.bs = load_outputs(run_dir, "bias_score")
        self.info = pd.read_pickle(os.path.join(run_dir, "prompts_info.pickle"))
        self.tasks = list(pd.unique(self.main.task))

    def task(self, task):
        s = self.main[self.main.task == task]
        labels = list(s.probs.iloc[0].keys())
        d = {"labels": labels, "P": as_matrix(s, labels), "gold": np.asarray(s.gold, dtype=object)}
        for m in ["cc", "dcc", "looc"]:
            if self.sub[m] is not None:
                q = self.sub[m][self.sub[m].task == task]
                d[f"Q_{m}"] = as_matrix(q, labels)
                d[f"g_{m}"] = np.asarray(q.gold, dtype=object)
        if self.bs is not None:
            b = self.bs[self.bs.task == task]
            d["P_bs"], d["gold_bs"] = as_matrix(b, labels), np.asarray(b.gold, dtype=object)
        demos = self.info.loc[task, "demonstrations_labels"] if task in self.info.index else []
        d["demo_labels"] = set(demos)
        d["K"] = len(labels)
        return d

    @staticmethod
    def priors(d):
        pr = {"ori": np.ones(d["K"]), "bc": d["P"].mean(axis=0)}
        if "Q_cc" in d:
            pr["cc"] = d["Q_cc"].mean(axis=0)
        if "Q_dcc" in d:
            pr["dcc"] = d["Q_dcc"].mean(axis=0)
        if "Q_looc" in d:
            pr["looc"] = class_conditional_prior(d["Q_looc"], d["g_looc"])
        return pr


def bootstrap_mean(x, n_boot=10000, seed=0):
    """Mean and 95% percentile bootstrap CI of x (one value per task)."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    rng = np.random.default_rng(seed)
    bm = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return len(x), x.mean(), np.percentile(bm, 2.5), np.percentile(bm, 97.5)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj
