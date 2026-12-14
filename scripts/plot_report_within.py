"""Report figure: how the within-entropy AUROC is computed, and why bins are pair-weighted.

One TOFU model and replication (Qwen2.5-0.5B, replication 3), unseen task, at
its undertrained epoch (2) and at 20 epochs. Each probe is a dot: x the MAP's
predictive entropy, y the posterior's MI score. Dashed lines cut the probes
into entropy quintiles; above each bin its class counts, AUROC and number of
(unseen, seen) pairs. The box gives the bin average weighted by bin size (the
old definition) and by pairs (the one used throughout).

  uv run python scripts/plot_report_within.py --dir hpc_results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import within_auroc as wa

UNSEEN, SEEN = "#7b3fbf", "#2a9d8f"  # validated pair (dataviz validate_palette.js, light)
KEY = "token/projected_measured MI"
PANELS = [("tofuh_qw25_eval3.json", "(a) undertrained (2 epochs)"),
          ("tofuh_qw25_3_ep20_eval.json", "(b) well fit (20 epochs)")]


def best_threshold(y, s):
    """Threshold on s (unseen = above) with the highest balanced accuracy, and that accuracy."""
    if y.all() or (~y).all():
        return None, None
    t = np.unique(s)
    cand = np.concatenate([[t[0] - 1e-12], (t[1:] + t[:-1]) / 2, [t[-1] + 1e-12]])
    tpr = np.array([(s[y] > c).mean() for c in cand])
    tnr = np.array([(s[~y] <= c).mean() for c in cand])
    i = int(np.argmax((tpr + tnr) / 2))
    return cand[i], (tpr[i] + tnr[i]) / 2


def fit_logistic(X, y, l2=1e-4, iters=50):
    """Class-balanced logistic regression by Newton steps on standardised features."""
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Z = np.c_[np.ones(len(X)), (X - mu) / sd]
    wt = np.where(y, 0.5 / y.mean(), 0.5 / (~y).mean())
    w = np.zeros(Z.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-Z @ w))
        g = Z.T @ (wt * (p - y)) + l2 * np.r_[0, w[1:]]
        Hm = (Z * (wt * p * (1 - p))[:, None]).T @ Z + l2 * np.eye(len(w))
        w -= np.linalg.solve(Hm, g)
    return w, mu, sd


def draw_boundaries(ax, x, h, s, y, edges):
    """(1) per bin, the threshold with the best balanced accuracy; (2) the p = 0.5 line of a logistic
    regression on (entropy, log MI), fitted on all probes of the panel (in sample: an illustration)."""
    accs = [None] * 5
    for k in range(5):
        m = (x >= 20 * k) & (x < 20 * k + 20)
        t, acc = best_threshold(y[m], s[m])
        if t is None:
            continue
        accs[k] = acc
        ax.plot([20 * k + 1, 20 * k + 19], [t, t], color="#111111", lw=1.6, solid_capstyle="butt",
                label="best threshold in each bin" if k == 0 else None, zorder=4)
    X = np.c_[h, np.log(s)]
    w, mu, sd = fit_logistic(X, y)
    o = np.argsort(x)
    # w0 + w1 (h - mu0)/sd0 + w2 (log s - mu1)/sd1 = 0  ->  log s on the boundary
    logs = mu[1] - sd[1] * (w[0] + w[1] * (h[o] - mu[0]) / sd[0]) / w[2]
    pred = (np.c_[np.ones(len(X)), (X - mu) / sd] @ w) > 0
    bacc = (pred[y].mean() + (~pred[~y]).mean()) / 2
    ax.plot(x[o], np.exp(logs), color="#d1495b", lw=1.4, ls="-", zorder=4,
            label="logistic regression on (entropy, log MI)")
    return accs, bacc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="hpc_results")
    ap.add_argument("--out", default="docs/fig_within.pdf")
    ap.add_argument("--width", type=float, default=7.0)
    ap.add_argument("--pgf", default=None)
    ap.add_argument("--boundary", action="store_true",
                    help="overlay decision boundaries: the best threshold in each bin (balanced accuracy) and a "
                         "logistic regression on (entropy, log MI)")
    args = ap.parse_args()
    d = Path(args.dir)
    plt.rcParams.update({"font.size": 8})
    if args.pgf:
        plt.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif"})
    W = args.width
    H = 3.0 if not args.boundary else 3.55
    fig, axes = plt.subplots(1, 2, figsize=(W, H), sharey=True)
    fig.subplots_adjust(left=0.95 / W, right=1 - 0.16 / W, top=1 - (0.74 if not args.boundary else 0.86) / H,
                        bottom=(0.55 if not args.boundary else 0.95) / H, wspace=0.06)
    rng = np.random.default_rng(0)
    for ax, (fname, title) in zip(axes, PANELS):
        r = json.loads((d / fname).read_text())["report"]
        pos, neg = wa.task_mask(r, "unseen")
        keep = pos | neg
        y = pos[keep]
        h = np.asarray(r["probe_scores"]["MAP entropy"])[keep]
        s = np.asarray(r["probe_scores"][KEY])[keep]
        det = wa.stratified(y, s, h)
        size_w = wa.stratified(y, s, h, weight="size")["value"]
        edges = np.quantile(h, np.linspace(0, 1, 6))
        # x = the probe's entropy rank (0-100 %): every quintile bin is then one fifth of the axis
        x = (np.argsort(np.argsort(h, kind="mergesort")) + 0.5) / len(h) * 100
        # seen first, unseen on top; a random draw order inside each class
        for cls, c, lab in ((~y, SEEN, "seen (trained) fact"), (y, UNSEEN, "unseen (never trained) fact")):
            idx = rng.permutation(np.flatnonzero(cls))
            ax.scatter(x[idx], s[idx], s=4, color=c, alpha=0.45, lw=0, label=lab, rasterized=not args.pgf)  # pgf: vector, no side images
        for e in (20, 40, 60, 80):
            ax.axvline(e, color="#333333", lw=0.7, ls=(0, (3, 2)))
        accs = bacc = None
        if args.boundary:
            accs, bacc = draw_boundaries(ax, x, h, s, y, edges)
        ax.set_yscale("log")
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_ylim(2e-7, 2e-2)
        # per-bin annotation, centred in the bin on the log axis
        for k, b in enumerate(det["bins"]):
            xc = 20 * k + 10
            a = "--" if b["auroc"] is None else f"{b['auroc']:.2f}"
            pairs = b["n_pos"] * b["n_neg"]
            ptxt = "0" if pairs == 0 else (f"{pairs / 1000:.0f}k" if pairs >= 1000 else str(pairs))
            cut = "" if accs is None else "\n" + ("--" if accs[k] is None else f"{accs[k]:.2f}")
            ax.text(xc, 1.02, f"{b['n_pos']} / {b['n_neg']}\n{a}{cut}\n{ptxt}\n{edges[k]:.2g}–{edges[k + 1]:.2g}", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=6.3, linespacing=1.15)
        box = f"weighted by pairs: {det['value']:.3f}\nweighted by bin size: {size_w:.3f}"
        if bacc is not None:
            box += f"\nlogistic regression, bal. acc.: {bacc:.2f}"
        ax.text(0.03, 0.04, box,
                transform=ax.transAxes, fontsize=7, va="bottom",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbbbbb", lw=0.6))
        ax.set_title(title, fontsize=8.5, pad=42 if accs is None else 50)
        ax.grid(alpha=0.2, lw=0.5)
    fig.text(0.5 + 0.43 / W, 0.04 if not args.boundary else 0.42 / H, "rank of the MAP's predictive entropy among the probes (%)",
             ha="center", va="bottom")
    axes[0].set_ylabel("posterior MI score (log scale)")
    axes[0].text(-0.02, 1.02, "unseen / seen\nAUROC\n" + ("best cut, bal. acc.\n" if args.boundary else "") + "pairs\nentropy (nats)", transform=axes[0].transAxes, ha="right",
                 va="bottom", fontsize=6.3, linespacing=1.15, color="#555555")
    if args.boundary:  # one legend under the figure, clear of the points
        hs, ls = axes[0].get_legend_handles_labels()
        leg = fig.legend(hs, ls, loc="lower center", ncol=2, fontsize=6.5, markerscale=3, frameon=False, columnspacing=2.5,
                         bbox_to_anchor=(0.5 + 0.43 / W, 0.0))
    else:
        leg = axes[0].legend(loc="upper left", fontsize=7, markerscale=3, frameon=True, framealpha=0.9)
    for lh in leg.legend_handles:
        if hasattr(lh, "get_offsets"):  # scatter markers: opaque in the legend
            lh.set_alpha(1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300)
    fig.savefig(Path(args.out).with_suffix(".png"), dpi=200)
    if args.pgf:
        fig.savefig(args.pgf, backend="pgf")
        # log-axis tick labels use \mathdefault, which only matplotlib's own preamble defines
        pg = Path(args.pgf)
        pg.write_text("\\providecommand{\\mathdefault}[1]{#1}%\n" + pg.read_text())
    print("wrote", args.out)


if __name__ == "__main__":
    main()
