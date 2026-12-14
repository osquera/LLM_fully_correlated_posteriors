"""Report figure: the MAP's predictive entropy against the posterior's MI, per probe.

One TOFU model and replication (Qwen2.5-0.5B, replication 3), unseen task, at
its undertrained epoch (2) and at 20 epochs. Each probe is a dot, coloured by
whether its fact was trained. The box gives the AUROC of each axis alone
(the posterior's MI, and the MAP's confidence 1 - max p as the free baseline).

  uv run python scripts/plot_report_scatter.py --dir hpc_results \\
      [--pgf docs/draft_results/Figures/fig_scatter.pgf --width 6.5]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import within_auroc as wa

UNSEEN, SEEN = "#7b3fbf", "#2a9d8f"  # validated pair (dataviz validate_palette.js, light), as fig_within
KEY = "token/projected_measured MI"
PANELS = [("tofuh_qw25_eval3.json", "(a) undertrained (2 epochs)"),
          ("tofuh_qw25_3_ep20_eval.json", "(b) well fit (20 epochs)")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="hpc_results")
    ap.add_argument("--out", default="docs/fig_scatter.pdf")
    ap.add_argument("--width", type=float, default=7.0)
    ap.add_argument("--pgf", default=None)
    args = ap.parse_args()
    d = Path(args.dir)
    plt.rcParams.update({"font.size": 8})
    if args.pgf:
        plt.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif"})
    W, H = args.width, 2.9
    fig, axes = plt.subplots(1, 2, figsize=(W, H), sharey=True)
    fig.subplots_adjust(left=0.75 / W, right=1 - 0.12 / W, top=1 - 0.3 / H, bottom=0.8 / H, wspace=0.06)
    rng = np.random.default_rng(0)
    for ax, (fname, title) in zip(axes, PANELS):
        r = json.loads((d / fname).read_text())["report"]
        pos, neg = wa.task_mask(r, "unseen")
        keep = pos | neg
        y = pos[keep]
        sc = r["probe_scores"]
        h = np.asarray(sc["MAP entropy"])[keep]
        s = np.asarray(sc[KEY])[keep]
        for cls, c, lab in ((~y, SEEN, "seen (trained) fact"), (y, UNSEEN, "unseen (never trained) fact")):
            idx = rng.permutation(np.flatnonzero(cls))
            ax.scatter(h[idx], s[idx], s=4, color=c, alpha=0.45, lw=0, label=lab, rasterized=not args.pgf)
        a_mi = wa.raw(r, KEY)
        a_conf = wa.raw(r, "MAP 1-conf")
        ax.text(0.97, 0.04, f"AUROC, posterior MI: {a_mi:.2f}\nAUROC, MAP 1-conf: {a_conf:.2f}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=7,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#bbbbbb", lw=0.6))
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1.5e-3, 5)
        ax.set_ylim(2e-7, 2e-2)
        ax.set_title(title, fontsize=8.5)
        ax.grid(alpha=0.2, lw=0.5)
        ax.spines[["top", "right"]].set_visible(False)
        print(title, "AUROC MI", round(a_mi, 3), "1-conf", round(a_conf, 3), "n", int(y.sum()), int((~y).sum()))
    axes[0].set_ylabel("posterior MI (log scale)")
    fig.text(0.5 + 0.32 / W, 0.32 / H, "predictive entropy of the fine-tuned model, nats (log scale)",
             ha="center", va="bottom")
    hs, ls = axes[0].get_legend_handles_labels()
    leg = fig.legend(hs, ls, loc="lower center", ncol=2, fontsize=7, markerscale=3, frameon=False,
                     bbox_to_anchor=(0.5 + 0.32 / W, 0.0))
    for lh in leg.legend_handles:
        lh.set_alpha(1)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=300)
    fig.savefig(Path(args.out).with_suffix(".png"), dpi=200)
    if args.pgf:
        Path(args.pgf).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.pgf, backend="pgf")
        pg = Path(args.pgf)  # log-axis tick labels use \mathdefault
        pg.write_text("\\providecommand{\\mathdefault}[1]{#1}%\n" + pg.read_text())
    print("wrote", args.out)


if __name__ == "__main__":
    main()
