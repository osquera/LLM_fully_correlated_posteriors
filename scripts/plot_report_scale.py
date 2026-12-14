"""Report figure: AUROC against model size, both regimes.

(a) TOFU (undertrained), unseen; (b) biographies (well fit), unseen;
(c) biographies, wrong answers. Plain AUROC, mean of 3 corpora,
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
DATA = {  # plain AUROC, mean of 3 replications (scripts/report_tables_within.py with n_bins=1, Figure 1)
    "(a) TOFU, unseen (undertrained)": {
        # 135M: 3 epochs, 48 members (equal cost); 360M: 3 epochs, 16 members (E55);
        # 1.7B / Qwen: 2 epochs, 16 members
        "post": ([0.925, 0.942, 0.916], {"Qwen2.5-0.5B": 0.925, "Qwen3-0.6B": 0.923}),
        "ens": ([0.847, 0.880, 0.773], {"Qwen2.5-0.5B": 0.823, "Qwen3-0.6B": 0.815}),
        "map": ([0.748, 0.766, 0.735], {"Qwen2.5-0.5B": 0.773, "Qwen3-0.6B": 0.766}),
    },
    "(b) biographies, unseen (well fit)": {
        "post": ([0.844, 0.899, 0.930], {"Qwen2.5-0.5B": 0.744, "Qwen3-0.6B": 0.753}),
        "ens": ([0.903, 0.944, 0.975], {"Qwen2.5-0.5B": 0.755, "Qwen3-0.6B": 0.784}),
        "map": ([0.786, 0.848, 0.903], {"Qwen2.5-0.5B": 0.711, "Qwen3-0.6B": 0.708}),
    },
    "(c) biographies, wrong answers": {
        "post": ([0.879, 0.917, 0.941], {"Qwen2.5-0.5B": 0.826, "Qwen3-0.6B": 0.805}),
        "ens": ([0.801, 0.829, 0.783], {"Qwen2.5-0.5B": 0.731, "Qwen3-0.6B": 0.712}),
        "map": ([0.864, 0.900, 0.940], {"Qwen2.5-0.5B": 0.827, "Qwen3-0.6B": 0.808}),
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
        ax.set_ylim(0.65, 1.0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("AUROC")
    axes[0].annotate("48 members,\n3 epochs", (135e6, 0.847), xytext=(4, -24), textcoords="offset points",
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
