"""Within-entropy AUROC, recomputed from the per-probe scores an eval JSON stores.

The question it answers: among probes the MAP is *equally unsure about*, does
the score rank the positives (unseen fact / wrong answer) above the negatives?

  1. Pool the task's probes (both classes) and cut them into five equal-count
     bins (quintiles) of the MAP's predictive entropy.
  2. In each bin with both classes, the AUROC: the share of (positive,
     negative) pairs in that bin that the score orders correctly (ties 1/2).
  3. Average the bins, each weighted by its number of (positive, negative)
     pairs. Equivalently: over *all* positive-negative pairs that share an
     entropy bin, the share ordered correctly.

Step 3 used to weight each bin by its number of probes (evaluate_bio.py,
``stratified_auroc``). That lets a bin with 1 positive and 509 negatives count
as much as a balanced one, and its AUROC is decided by where that one probe
happens to rank: at 20 epochs, where the MAP's entropy alone almost separates
the classes, the measure then swings 0.5-1.0 between replications. Pair
weighting gives such a bin the weight of its 509 pairs, not of 510 probes, and
is unchanged when the bins are balanced (undertrained models).

  from within_auroc import within, subset_mean
  within(report, "token/projected_measured MI", "unseen")
"""

from __future__ import annotations

import numpy as np

N_BINS = 5
FREQ_TASKS = {"unseen": (lambda f: f == 0, lambda f: f >= 1),
              "rare": (lambda f: f <= 1, lambda f: f >= 8)}


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    """P(score of a positive > score of a negative), ties counted 1/2."""
    pos, neg = s[y], s[~y]
    order = np.argsort(np.concatenate([neg, pos]), kind="mergesort")
    allv = np.concatenate([neg, pos])[order]
    # average ranks with ties
    ranks = np.empty(len(allv))
    i = 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1] == allv[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(allv))
    r[order] = ranks
    n1, n0 = len(pos), len(neg)
    return float((r[n0:].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def stratified(y, s, strata, n_bins=N_BINS, weight="pairs"):
    """Per-bin AUROC in quantile bins of ``strata``; weight 'pairs' or 'size'."""
    y, s, strata = np.asarray(y, bool), np.asarray(s, float), np.asarray(strata, float)
    edges = np.quantile(strata, np.linspace(0, 1, n_bins + 1))
    b = np.searchsorted(edges[1:-1], strata, side="left")  # = torch.bucketize(right=False)
    bins, tot, w = [], 0.0, 0.0
    for k in range(n_bins):
        m = b == k
        npos, nneg = int(y[m].sum()), int((~y[m]).sum())
        a = auroc(y[m], s[m]) if npos and nneg else None
        bins.append({"n_pos": npos, "n_neg": nneg, "auroc": a,
                     "lo": float(strata[m].min()) if m.any() else None,
                     "hi": float(strata[m].max()) if m.any() else None})
        if a is not None:
            wk = npos * nneg if weight == "pairs" else npos + nneg
            tot += a * wk
            w += wk
    return {"value": tot / w if w else float("nan"), "bins": bins}


def task_mask(report, task):
    """(positive, negative) boolean masks over the stored probes."""
    f = np.asarray(report["probe_freq"])
    if task == "wrong":
        c = np.asarray(report["probe_correct"], bool)
        return (f >= 1) & ~c, (f >= 1) & c
    p, n = FREQ_TASKS[task]
    return p(f), n(f)


def within_detail(report, key, task="unseen", weight="pairs", n_bins=N_BINS):
    pos, neg = task_mask(report, task)
    keep = pos | neg
    sc = report["probe_scores"]
    return stratified(pos[keep], np.asarray(sc[key])[keep], np.asarray(sc["MAP entropy"])[keep],
                      n_bins=n_bins, weight=weight)


def within(report, key, task="unseen", weight="pairs", n_bins=N_BINS):
    """Within-entropy AUROC; n_bins=1 is the plain (raw) AUROC."""
    return within_detail(report, key, task, weight, n_bins)["value"]


def raw(report, key, task="unseen"):
    """Plain AUROC of the task (no entropy bins): what the report uses since 2026-12-14."""
    return within(report, key, task, n_bins=1)


def subset_mean(report, k, task="unseen", family="baseline/lora_ensemble", weight="pairs", n_bins=N_BINS):
    """Mean over the disjoint k-member groups the eval scored (keys family[k:j] MI)."""
    keys = [x for x in report["probe_scores"] if x.startswith(f"{family}[{k}:") and x.endswith(" MI")]
    return float(np.mean([within(report, x, task, weight, n_bins) for x in keys])) if keys else None
