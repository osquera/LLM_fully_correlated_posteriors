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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="hpc_results")
    ap.add_argument("--out", default="docs/fig_within.pdf")
    ap.add_argument("--width", type=float, default=7.0)
    ap.add_argument("--pgf", default=None)
    args = ap.parse_args()
    d = Path(args.dir)
    plt.rcParams.update({"font.size": 8})
    if args.pgf:
        plt.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif"})
    W = args.width
    H = 3.0
    fig, axes = plt.subplots(1, 2, figsize=(W, H), sharey=True)
    fig.subplots_adjust(left=0.95 / W, right=1 - 0.16 / W, top=1 - 0.74 / H, bottom=0.55 / H, wspace=0.06)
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
            ax.text(xc, 1.02, f"{b['n_pos']} / {b['n_neg']}\n{a}\n{ptxt}\n{edges[k]:.2g}–{edges[k + 1]:.2g}", transform=ax.get_xaxis_transform(),
                    ha="center", va="bottom", fontsize=6.3, linespacing=1.15)
        ax.text(0.03, 0.04, f"weighted by pairs: {det['value']:.2f}\nweighted by bin size: {size_w:.2f}",
                transform=ax.transAxes, fontsize=7, va="bottom",
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbbbbb", lw=0.6))
        ax.set_title(title, fontsize=8.5, pad=42)
        ax.grid(alpha=0.2, lw=0.5)
    fig.text(0.5 + 0.43 / W, 0.04, "rank of the MAP's predictive entropy among the probes (%)",
             ha="center", va="bottom")
    axes[0].set_ylabel("posterior MI score (log scale)")
    axes[0].text(-0.02, 1.02, "unseen / seen\nAUROC\npairs\nentropy (nats)", transform=axes[0].transAxes, ha="right",
                 va="bottom", fontsize=6.3, linespacing=1.15, color="#555555")
    leg = axes[0].legend(loc="upper left", fontsize=7, markerscale=3, frameon=True, framealpha=0.9)
    for lh in leg.legend_handles:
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
