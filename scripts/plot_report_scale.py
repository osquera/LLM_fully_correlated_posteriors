"""Report figure: AUROC against model size, both regimes.

(a) TOFU (undertrained), unseen; (b) biographies (well fit), unseen;
(c) biographies, wrong answers. Within-entropy AUROC, mean of 3 corpora,
as in the report's Tables tab:tofu and tab:bio (EXPERIMENTS.md E38, E39,
E45, E48, E50). SmolLM2 sizes are joined; the two Qwen models are drawn as
separate open markers, since a second family is not a point on the same
scaling curve.

  uv run python scripts/plot_report_scale.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

C = {"post": "#257de0", "ens": "#f47230", "map": "#8a8a8a"}
SMOL = [135e6, 360e6, 1.7e9]
QWEN = {"Qwen2.5-0.5B": (494e6, "s"), "Qwen3-0.6B": (596e6, "^")}

# method -> (SmolLM2 values at SMOL, {qwen: value}); None = not run
DATA = {  # within-entropy AUROC, bins weighted by pairs (scripts/report_tables_within.py, Figure 1)
    "(a) TOFU, unseen (undertrained)": {
        # 135M: 3 epochs, 48 members (equal cost); 360M: 3 epochs, 16 members (E55);
        # 1.7B / Qwen: 2 epochs, 16 members
        "post": ([0.932, 0.924, 0.895], {"Qwen2.5-0.5B": 0.904, "Qwen3-0.6B": 0.902}),
        "ens": ([0.817, 0.826, 0.713], {"Qwen2.5-0.5B": 0.729, "Qwen3-0.6B": 0.727}),
    },
    "(b) biographies, unseen (well fit)": {
        "post": ([0.737, 0.770, 0.785], {"Qwen2.5-0.5B": 0.646, "Qwen3-0.6B": 0.670}),
        "ens": ([0.826, 0.857, 0.929], {"Qwen2.5-0.5B": 0.678, "Qwen3-0.6B": 0.716}),
        "map": ([0.562, 0.575, 0.665], {"Qwen2.5-0.5B": 0.573, "Qwen3-0.6B": 0.580}),
    },
    "(c) biographies, wrong answers": {
        "post": ([0.730, 0.752, 0.747], {"Qwen2.5-0.5B": 0.650, "Qwen3-0.6B": 0.648}),
        "ens": ([0.681, 0.720, 0.669], {"Qwen2.5-0.5B": 0.583, "Qwen3-0.6B": 0.588}),
        "map": ([0.688, 0.670, 0.743], {"Qwen2.5-0.5B": 0.656, "Qwen3-0.6B": 0.656}),
    },
}
STYLE = {"post": dict(ls="-", lw=2), "ens": dict(ls="-", lw=2), "map": dict(ls="--", lw=1.2)}
LABEL = {"post": "posterior", "ens": "LoRA ensemble", "map": "MAP 1-conf"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="docs/fig_scale.pdf")
    args = ap.parse_args()

    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, (title, methods) in zip(axes, DATA.items()):
        for m, (smol, qwen) in methods.items():
            pts = [(x, y) for x, y in zip(SMOL, smol) if y is not None]
            ax.plot(*zip(*pts), marker="o", ms=4, color=C[m], **STYLE[m])
            for q, y in qwen.items():
                x, mk = QWEN[q]
                ax.plot([x], [y], mk, ms=5, mfc="white", mec=C[m], mew=1.3)
        ax.set_xscale("log")
        ax.set_xticks(SMOL)
        ax.set_xticklabels(["135M", "360M", "1.7B"])
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xlim(100e6, 2.3e9)
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel("parameters")
        ax.set_ylim(0.5, 1.0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("AUROC (within entropy)")
    axes[0].annotate("48 members,\n3 epochs", (135e6, 0.813), xytext=(4, -22), textcoords="offset points",
                     fontsize=6.5, color="#666666")

    handles = [Line2D([], [], color=C[m], marker="o", ms=4, **STYLE[m], label=LABEL[m]) for m in ("post", "ens", "map")]
    handles += [Line2D([], [], color="#444444", marker="o", ms=4, ls="-", lw=1, label="SmolLM2")]
    handles += [Line2D([], [], color="#444444", marker=mk, ms=5, mfc="white", ls="", label=q)
                for q, (_, mk) in QWEN.items()]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(Path(args.out).with_suffix(".png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
