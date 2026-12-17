"""Compute Macro-F1, RSD and BiasScore for a finished run, uncalibrated and
under CC, DCC, LOOC and Batch Calibration (BC).

Each calibration method estimates one label prior per task and divides every
test prediction by it (Section 4.2 of the paper):

  CC    mean prediction over three content-free inputs     (sub-directory cc/)
  DCC   mean prediction over random-word inputs            (sub-directory dc/)
  LOOC  held-out demonstration predictions, averaged within
        each demonstrated label and then across labels     (sub-directory looc/)
  BC    mean prediction over the task's unlabelled test inputs (no extra
        forward passes; the same prior is used for BiasScore)

Writes task_metrics.csv (one row per task) and mean_metrics.json to the run
directory.
"""
import argparse
import logging
import os

import numpy as np
import pandas as pd

from src.superni.utils.metrics import f1, rsd, bias_score

logger = logging.getLogger(__name__)
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%m/%d/%Y %H:%M:%S",
    level=logging.INFO,
)


def _calibrate(task_probs, prior):
    if prior is None:
        return task_probs
    task_probs = task_probs * prior
    return task_probs / task_probs.sum(axis=1).values[:, np.newaxis]


def compute_f1_and_rsd_per_task(probs, gold_labels, tasks, calibration_params=None):
    f1_per_task, rsd_per_task = dict(), dict()
    for task in np.unique(tasks):
        task_gold_labels = gold_labels[tasks == task]
        task_probs = probs[tasks == task].apply(pd.Series)  # Series of dicts -> DataFrame
        task_probs = _calibrate(task_probs, None if calibration_params is None else calibration_params[task])
        task_preds = task_probs.idxmax(axis=1).values
        f1_per_task[task] = f1(task_gold_labels, task_preds, average='macro', labels=np.unique(task_gold_labels))
        rsd_per_task[task] = rsd(task_gold_labels, task_preds)
    return f1_per_task, rsd_per_task


def compute_bias_score_per_task(probs, gold_labels, tasks, calibration_params=None):
    bias_score_per_task = dict()
    for task in np.unique(tasks):
        task_gold_labels = gold_labels[tasks == task]
        task_probs = probs[tasks == task].apply(pd.Series)
        task_probs = _calibrate(task_probs, None if calibration_params is None else calibration_params[task])
        bias_score_per_task[task] = bias_score(task_gold_labels, task_probs)
    return bias_score_per_task


def compute_task_calibration_parameters(probs, tasks, gold_labels=None):
    """Return {task: 1 / prior}. Without gold labels the prior is the mean
    prediction (CC, DCC); with gold labels it is averaged within each label and
    then across labels (LOOC), so labels absent from the inputs do not contribute."""
    params = dict()
    for task in np.unique(tasks):
        task_probs = probs[tasks == task].apply(pd.Series)
        if gold_labels is None:
            prior = task_probs.mean(axis=0).values
        else:
            task_gold_labels = gold_labels[tasks == task]
            prior = np.mean([task_probs[task_gold_labels == label].mean(axis=0)
                             for label in np.unique(task_gold_labels)], axis=0)
        params[task] = 1.0 / prior
    return params


def compute_bc_parameters(probs, tasks):
    """Batch Calibration (Zhou et al., 2024): prior = mean prediction over the
    task's unlabelled test inputs."""
    params = dict()
    for task in np.unique(tasks):
        prior = probs[tasks == task].apply(pd.Series).mean(axis=0).values
        params[task] = 1.0 / np.clip(prior, 1e-8, None)
    return params


def compute_metrics_for_experiment(output_dir):
    task_metrics = dict()

    main = pd.read_pickle(os.path.join(output_dir, "full_outputs.pickle"))
    probs, gold_labels, tasks = main['probs'], main['gold'], main['task']
    task_metrics['macro_f1'], task_metrics['rsd'] = compute_f1_and_rsd_per_task(probs, gold_labels, tasks)

    bs_path = os.path.join(output_dir, "bias_score", "full_outputs.pickle")
    has_bias_score = os.path.exists(bs_path)
    if has_bias_score:
        bs = pd.read_pickle(bs_path)
        bs_probs, bs_gold, bs_tasks = bs['probs'], bs['gold'], bs['task']
        task_metrics['bias_score'] = compute_bias_score_per_task(bs_probs, bs_gold, bs_tasks)

    for method in ['cc', 'dc', 'looc']:
        path = os.path.join(output_dir, method, "full_outputs.pickle")
        if not os.path.exists(path):
            continue
        cal = pd.read_pickle(path)
        cal_gold = cal['gold'] if method == 'looc' else None
        params = compute_task_calibration_parameters(cal['probs'], cal['task'], gold_labels=cal_gold)
        task_metrics[f'{method}_macro_f1'], task_metrics[f'{method}_rsd'] = \
            compute_f1_and_rsd_per_task(probs, gold_labels, tasks, calibration_params=params)
        if has_bias_score:
            task_metrics[f'{method}_bias_score'] = \
                compute_bias_score_per_task(bs_probs, bs_gold, bs_tasks, calibration_params=params)

    bc_params = compute_bc_parameters(probs, tasks)
    task_metrics['bc_macro_f1'], task_metrics['bc_rsd'] = \
        compute_f1_and_rsd_per_task(probs, gold_labels, tasks, calibration_params=bc_params)
    if has_bias_score:
        # the BC prior always comes from the test inputs, so BiasScore on the
        # held-out examples is not fit to those examples
        task_metrics['bc_bias_score'] = compute_bias_score_per_task(
            bs_probs, bs_gold, bs_tasks, calibration_params=bc_params)

    task_metrics = pd.DataFrame(task_metrics)
    task_metrics.to_csv(os.path.join(output_dir, "task_metrics.csv"))
    means = task_metrics.mean()
    means.to_json(os.path.join(output_dir, "mean_metrics.json"), indent=4)

    names = {'': 'Uncalibrated', 'cc_': 'CC', 'dc_': 'DCC', 'looc_': 'LOOC', 'bc_': 'BC'}
    for prefix, name in names.items():
        for metric, label in [('macro_f1', 'Macro-F1'), ('rsd', 'RSD'), ('bias_score', 'BiasScore')]:
            if f'{prefix}{metric}' in means:
                logger.info(f"{name} - {label}: {means[f'{prefix}{metric}']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_dir", required=True, help="Run directory written by run_completions_eval.")
    compute_metrics_for_experiment(ap.parse_args().output_dir)
