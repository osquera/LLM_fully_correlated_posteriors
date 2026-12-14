"""Report figure: what the number of entropy bins does to the within-entropy AUROC.

TOFU, unseen task, all five models, means over the 3 replications (bands: their
range). For 1 / 2 / 3 / 5 / 10 / 20 equal-count bins of the MAP's predictive
entropy, the pair-weighted within-entropy AUROC of the posterior's MI, the
8-member LoRA ensemble's MI and the MAP's own confidence. One bin is the plain
AUROC. (a) At each model's undertrained epoch, (b) at 20 epochs. (c) The share of
all (unseen, seen) pairs that fall in the same bin, i.e. that the measure still
compares: the more bins, the fewer pairs, and once the model is fit the MAP's
entropy alone already separates most of them.

  uv run python scripts/plot_report_bins.py --dir hpc_results [--pgf docs/draft_results/Figures/fig_bins.pgf]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import within_auroc as wa

C = {"post": "#257de0", "ens": "#f47230", "map": "#8a8a8a"}
BINS = [1, 2, 3, 5, 10, 20]
REPS = (1, 2, 3)
POST = "token/projected_measured MI"


def ep135(s, e):
    return f"tofuh_ep{e}_eval.json" if s == 1 else f"tofuh{s}_ep{e}_eval.json"


# name, undertrained eval file, 20-epoch eval file
MODELS = [
    ("SmolLM2-135M", "tofuh_n48_eval{s}.json", lambda s: ep135(s, 20)),
    ("SmolLM2-360M", "tofuh360_eval{s}.json", "tofuh360_{s}_ep20_eval.json"),
    ("Qwen2.5-0.5B", "tofuh_qw25_eval{s}.json", "tofuh_qw25_{s}_ep20_eval.json"),
    ("Qwen3-0.6B", "tofuh_qw3_eval{s}.json", "tofuh_qw3_{s}_ep20_eval.json"),
    ("SmolLM2-1.7B", "tofuh1p7_eval{s}.json", "tofuh1p7_{s}_ep20_eval.json"),
]


def curves(r, ens_key):
    """AUROC per bin count for each method, and the share of (pos, neg) pairs that share a bin."""
    pos, neg = wa.task_mask(r, "unseen")
    keep = pos | neg
    y = pos[keep]
    h = np.asarray(r["probe_scores"]["MAP entropy"])[keep]
    keys = {"post": POST, "ens": ens_key, "map": "MAP 1-conf"}
    out = {m: [] for m in keys}
    share = []
    total = y.sum() * (~y).sum()
    for n in BINS:
        for m, k in keys.items():
            out[m].append(wa.stratified(y, np.asarray(r["probe_scores"][k])[keep], h, n_bins=n)["value"])
        det = wa.stratified(y, np.asarray(r["probe_scores"][POST])[keep], h, n_bins=n)
        share.append(sum(b["n_pos"] * b["n_neg"] for b in det["bins"]) / total)
    return out, share


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="hpc_results")
    ap.add_argument("--out", default="docs/fig_bins.pdf")
    ap.add_argument("--width", type=float, default=8.8)
    ap.add_argument("--pgf", default=None)
    args = ap.parse_args()
    d = Path(args.dir)
    plt.rcParams.update({"font.size": 8})
    if args.pgf:
        plt.rcParams.update({"pgf.texsystem": "pdflatex", "pgf.rcfonts": False, "font.family": "serif"})
    W = args.width
    H = 5.6 * min(1.0, W / 8.8) + 0.4
    fig = plt.figure(figsize=(W, H))
    gs = fig.add_gridspec(3, len(MODELS), height_ratios=[1, 1, 0.6], hspace=0.38, wspace=0.12,
                          left=0.62 / W, right=1 - 0.05 / W, top=1 - 0.3 / H, bottom=0.78 / H)
    axes = np.empty((3, len(MODELS)), dtype=object)
    for i in range(3):
        for j in range(len(MODELS)):
            axes[i, j] = fig.add_subplot(gs[i, j], sharey=axes[i, 0] if j else None)
            if j:
                axes[i, j].tick_params(labelleft=False)
    for j, (name, f0, f20) in enumerate(MODELS):
        shares = {}
        for i, (pat, ens_key, tag) in enumerate(((f0, "baseline/lora_ensemble[8:0] MI", "undertrained"),
                                                 (f20, "baseline/lora_ensemble MI", "20 epochs"))):
            ax = axes[i, j]
            res = []
            for s in REPS:
                p = d / (pat(s) if callable(pat) else pat.format(s=s))
                if p.exists():
                    res.append(curves(json.loads(p.read_text())["report"], ens_key))
            for m, lab in (("post", "posterior MI"), ("ens", "ensemble (8) MI"), ("map", "MAP 1-conf")):
                v = np.array([r[0][m] for r in res])
                ax.fill_between(BINS, v.min(0), v.max(0), color=C[m], alpha=0.18, lw=0)
                ax.plot(BINS, v.mean(0), "o-" if m != "map" else "o--", color=C[m], lw=1.8 if m != "map" else 1,
                        ms=3, label=lab)
            shares[tag] = np.mean([r[1] for r in res], 0)
            print(name, tag, len(res), {m: np.round(np.mean([r[0][m] for r in res], 0), 3).tolist()
                                        for m in ("post", "ens", "map")}, "share", np.round(shares[tag], 3).tolist())
            ax.axvline(5, color="#000000", lw=0.6, ls=(0, (2, 2)), alpha=0.6)
            ax.axhline(0.5, color="#000000", lw=0.6, ls=":", alpha=0.5)
            ax.set_ylim(0.5, 1.01)
        c = axes[2, j]
        c.plot(BINS, shares["undertrained"], "o-", color="#444444", lw=1.4, ms=3, label="undertrained")
        c.plot(BINS, shares["20 epochs"], "s--", color="#444444", lw=1.0, ms=3, mfc="white", label="20 epochs")
        c.axvline(5, color="#000000", lw=0.6, ls=(0, (2, 2)), alpha=0.6)
        c.set_ylim(0, 1.05)
        for ax in axes[:, j]:
            ax.set_xscale("log")
            ax.set_xticks(BINS)
            ax.set_xticklabels([str(b) for b in BINS], fontsize=6.5)
            ax.xaxis.set_minor_locator(plt.NullLocator())
            ax.set_xlim(0.85, 24)
            ax.grid(axis="y", alpha=0.3)
            ax.spines[["top", "right"]].set_visible(False)
        axes[0, j].set_title(name, fontsize=8.5)
    axes[0, 0].set_ylabel("(a) undertrained\nunseen AUROC")
    axes[1, 0].set_ylabel("(b) 20 epochs, well fit\nunseen AUROC")
    axes[2, 0].set_ylabel("(c) share of pairs\ncompared")
    axes[2, len(MODELS) // 2].set_xlabel("number of entropy bins (1 = plain AUROC; dashed line: the 5 used)")
    h1, l1 = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[2, 0].get_legend_handles_labels()
    l2 = [f"(c) {t}" for t in l2]
    fig.legend(h1 + h2, l1 + l2, loc="lower center", ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 0.0))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    fig.savefig(Path(args.out).with_suffix(".png"), dpi=200)
    if args.pgf:
        Path(args.pgf).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.pgf, backend="pgf")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
