"""Report figure: never-trained facts vs wrong answers, undertrained TOFU.

At each model's undertrained epoch, within-entropy AUROC of the MAP's
confidence (1 fine-tune), the largest LoRA ensemble (48 members at 135M, 16
elsewhere) and the full posterior, on (a) unseen probes (f = 0 vs f >= 1)
and (b) wrong answers (trained probes the MAP gets wrong vs right). Dots are
means over the replications present, bars their range.

  uv run python scripts/plot_report_tasks.py --dir hpc_results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

C = {"post": "#257de0", "ens": "#f47230", "map": "#8a8a8a"}
KEYS = {"map": "MAP 1-conf", "ens": "baseline/lora_ensemble MI", "post": "token/projected_measured MI"}
LABEL = {"map": "MAP 1-conf (1 fine-tune)", "ens": "LoRA ensemble (largest)", "post": "posterior, full"}
MODELS = [  # name, E0 eval file pattern (largest ensemble at E0)
    ("SmolLM2-135M, 3 ep", "tofuh_n48_eval{s}.json"),
    ("SmolLM2-360M, 3 ep", "tofuh360_eval{s}.json"),
    ("Qwen2.5-0.5B, 2 ep", "tofuh_qw25_eval{s}.json"),
    ("Qwen3-0.6B, 2 ep", "tofuh_qw3_eval{s}.json"),
    ("SmolLM2-1.7B, 2 ep", "tofuh1p7_eval{s}.json"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="hpc_results")
    ap.add_argument("--out", default="docs/fig_tasks.pdf")
    args = ap.parse_args()
    d = Path(args.dir)

    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for ax, task, title in zip(axes, ("unseen", "wrong"),
                               ("(a) never-trained facts (unseen)", "(b) errors on trained facts (wrong)")):
        for i, (name, pat) in enumerate(MODELS):
            reps = [json.loads(p.read_text())["report"] for s in (1, 2, 3) if (p := d / pat.format(s=s)).exists()]
            for k, dy in (("map", 0.22), ("ens", 0.0), ("post", -0.22)):
                v = np.array([r["tasks"][task][KEYS[k]]["within_entropy"] for r in reps])
                y = i + dy
                ax.plot([v.min(), v.max()], [y, y], color=C[k], lw=1.2, alpha=0.6)
                ax.plot([v.mean()], [y], "o", color=C[k], ms=5, label=LABEL[k] if i == 0 else None)
            if len(reps) < 3:
                ax.annotate(f"{len(reps)} repl.", (0.995, i), xycoords=("axes fraction", "data"), ha="right",
                            va="center", fontsize=6.5, color="#888888")
            print(task, name, len(reps), {k: round(float(np.mean(
                [r["tasks"][task][KEYS[k]]["within_entropy"] for r in reps])), 3) for k in KEYS})
        ax.axvline(0.5, color="#000000", lw=0.6, ls=":", alpha=0.5)
        ax.set_xlim(0.4, 1.0)
        ax.set_xlabel("AUROC (within entropy)")
        ax.set_title(title, fontsize=9)
        ax.grid(axis="x", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(range(len(MODELS)))
    axes[0].set_yticklabels([m[0] for m in MODELS])
    axes[0].invert_yaxis()
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(Path(args.out).with_suffix(".png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
