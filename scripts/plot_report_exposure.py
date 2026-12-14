"""Report figure: the effect of exposure f on TOFU (from the stored per-probe scores).

For each exposure f = 1 / 2 / 4 / 8 (times each trained pair is seen), the
AUROC of separating never-trained probes (f = 0) from trained probes seen f
times: the unseen task split by how well the trained side was trained.
Raw AUROC, not within entropy: from f = 4 on the trained pairs are memorised
and near-certain, so only 1-2 of the 5 entropy bins hold both classes and the
within-entropy AUROC rests on a sliver of the probes (it dips spuriously). Posterior, 8-member LoRA ensemble and the MAP's confidence; the
MAP's accuracy on the trained pairs at each f is printed along the top.
At each model's undertrained epoch; at 20 epochs every method separates every
f from f = 0 at raw AUROC >= 0.99 (--well-fit adds that row). Lines are means
over the three replications, bands their min-max.

  uv run python scripts/plot_report_exposure.py --dir hpc_results
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


C = {"post": "#257de0", "ens": "#f47230", "map": "#8a8a8a"}
FS = [1, 2, 4, 8]
REPS = (1, 2, 3)


def ep135(s, e):
    return f"tofuh_ep{e}_eval.json" if s == 1 else f"tofuh{s}_ep{e}_eval.json"


# name, undertrained epoch, its eval file, the 20-epoch eval file
MODELS = [
    ("SmolLM2-135M", 3, "tofuh_n48_eval{s}.json", lambda s: ep135(s, 20)),
    ("SmolLM2-360M", 3, "tofuh360_eval{s}.json", "tofuh360_{s}_ep20_eval.json"),
    ("Qwen2.5-0.5B", 2, "tofuh_qw25_eval{s}.json", "tofuh_qw25_{s}_ep20_eval.json"),
    ("Qwen3-0.6B", 2, "tofuh_qw3_eval{s}.json", "tofuh_qw3_{s}_ep20_eval.json"),
    ("SmolLM2-1.7B", 2, "tofuh1p7_eval{s}.json", "tofuh1p7_{s}_ep20_eval.json"),
]


def auroc(y, x):
    """P(score of a positive > score of a negative), by ranks."""
    r = np.argsort(np.argsort(x)) + 1.0
    n1 = y.sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def by_f(r, ens_key):
    """Raw AUROC of f = 0 vs f = k for each method, and MAP accuracy at each f."""
    f = np.array(r["probe_freq"])
    ps = r["probe_scores"]
    keys = {"post": "token/projected_measured MI", "ens": ens_key, "map": "MAP 1-conf"}
    out = {k: [] for k in keys}
    acc = [float(r["per_freq"][str(k)]["map_exact_acc"]) for k in FS]
    for k in FS:
        keep = (f == 0) | (f == k)
        y = f[keep] == 0
        for m, key in keys.items():
            out[m].append(auroc(y, np.array(ps[key])[keep]))
    return out, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="hpc_results")
    ap.add_argument("--out", default="docs/fig_exposure.pdf")
    ap.add_argument("--well-fit", action="store_true", help="add the 20-epoch row")
    ap.add_argument("--width", type=float, default=8.8, help="figure width in inches")
    ap.add_argument("--pgf", default=None, help="also write a .pgf for \\input, in the document's own font")
    args = ap.parse_args()
    d = Path(args.dir)

    plt.rcParams.update({"font.size": 8})
    if args.pgf:  # text is typeset by the document: serif, the document's font
        plt.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif"})
    nrow = 2 if args.well_fit else 1
    fig, axes = plt.subplots(nrow, len(MODELS), figsize=(args.width, 2.1 * nrow + 0.6), sharey=True, squeeze=False)
    for j, (name, e0, f0, f20) in enumerate(MODELS):
        for i, (pat, ens_key, row) in enumerate(((f0, "baseline/lora_ensemble[8:0] MI", "undertrained"),
                                                 (f20, "baseline/lora_ensemble MI", "20 epochs"))[:nrow]):
            ax = axes[i, j]
            res = []
            for s in REPS:
                p = d / (pat(s) if callable(pat) else pat.format(s=s))
                if p.exists():
                    res.append(by_f(json.loads(p.read_text())["report"], ens_key))
            if res:
                for m, lab in (("post", "posterior"), ("ens", "ensemble (8)"), ("map", "MAP 1-conf")):
                    v = np.array([r[0][m] for r in res])
                    if len(v) > 1:
                        ax.fill_between(FS, v.min(0), v.max(0), color=C[m], alpha=0.18, lw=0)
                    ax.plot(FS, v.mean(0), "o-" if m != "map" else "o--", color=C[m], lw=1.8 if m != "map" else 1,
                            ms=3, label=lab)
                acc = np.mean([r[1] for r in res], 0)
                for x, a in zip(FS, acc):
                    ax.text(x, 1.01, f"{a:.2f}", transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                            fontsize=6 if args.width > 7 else 5, color="#666666", clip_on=False)
                print(name, row, len(res), {m: np.round(np.mean([r[0][m] for r in res], 0), 3).tolist()
                                            for m in ("post", "ens", "map")}, "acc", np.round(acc, 2).tolist())
            if len(res) < 3:
                ax.text(0.97, 0.04, "running", transform=ax.transAxes, ha="right", va="bottom", fontsize=6,
                        color="#999999")
            ax.set_xscale("log", base=2)
            ax.set_xticks(FS)
            ax.set_xticklabels([str(k) for k in FS])
            ax.xaxis.set_minor_locator(plt.NullLocator())
            ax.set_xlim(0.8, 10)
            ax.set_ylim(0.4, 1.0)
            ax.axhline(0.5, color="#000000", lw=0.6, ls=":", alpha=0.5)
            ax.grid(axis="y", alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title(f"{name}\n", fontsize=8.5)
    axes[0, 0].set_ylabel("AUROC, $f=0$ vs $f$" if nrow == 1 else "(a) undertrained\nAUROC, $f=0$ vs $f$")
    if nrow == 2:
        axes[1, 0].set_ylabel("(b) 20 epochs, well fit\nAUROC, $f=0$ vs $f$")
    axes[-1, len(MODELS) // 2].set_xlabel("times each trained fact is seen ($f$)")
    fig.text(0.5, 0.965 if nrow == 2 else 0.93, "numbers along the top: the MAP's accuracy on the trained facts at that $f$",
             ha="center", fontsize=6.5, color="#666666")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.06 if nrow == 1 else 0.04, 1, 0.92 if nrow == 1 else 0.95))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(Path(args.out).with_suffix(".png"), dpi=200, bbox_inches="tight")
    if args.pgf:
        Path(args.pgf).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.pgf, backend="pgf")  # no tight crop: tight_layout keeps everything inside


if __name__ == "__main__":
    main()
