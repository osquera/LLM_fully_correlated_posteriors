"""Report figure: TOFU epoch sweep per corpus (SmolLM2-135M, E45 + E54).

One panel per corpus: unseen within-entropy AUROC of the posterior, the
8-member LoRA ensemble and the MAP's confidence against training length,
with the epochs where the posterior is ahead shaded. 3 epochs comes from
E45's 48-member files ([8:0] subset).

  uv run python scripts/plot_report_epochs.py --dir hpc_results
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

POST = "token/projected_measured MI"
ENS = "baseline/lora_ensemble MI"
C = {"post": "#257de0", "ens": "#f47230", "map": "#8a8a8a"}
EPOCHS = [3, 5, 8, 12, 20]


def within(path: Path, name: str) -> float:
    return json.loads(path.read_text())["report"]["tasks"]["unseen"][name]["within_entropy"]


def curves(d: Path, s: int):
    files = [d / f"tofuh_n48_eval{s}.json"] + [
        d / (f"tofuh_ep{e}_eval.json" if s == 1 else f"tofuh{s}_ep{e}_eval.json") for e in EPOCHS[1:]]
    ens = [within(files[0], "baseline/lora_ensemble[8:0] MI")] + [within(f, ENS) for f in files[1:]]
    return (np.array([within(f, POST) for f in files]), np.array(ens),
            np.array([within(f, "MAP 1-conf") for f in files]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="hpc_results")
    ap.add_argument("--out", default="docs/fig_epochs.pdf")
    args = ap.parse_args()
    d = Path(args.dir)

    plt.rcParams.update({"font.size": 9})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
    for ax, s in zip(axes, (1, 2, 3)):
        post, ens, mc = curves(d, s)
        ax.fill_between(EPOCHS, post, ens, where=post >= ens, interpolate=True, color=C["post"], alpha=0.12, lw=0)
        ax.fill_between(EPOCHS, post, ens, where=post < ens, interpolate=True, color=C["ens"], alpha=0.12, lw=0)
        ax.plot(EPOCHS, post, "o-", color=C["post"], lw=2, ms=4, label="posterior")
        ax.plot(EPOCHS, ens, "o-", color=C["ens"], lw=2, ms=4, label="LoRA ensemble (8)")
        ax.plot(EPOCHS, mc, "o--", color=C["map"], lw=1.2, ms=3, label="MAP 1-conf")
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(plt.NullLocator())
        ax.set_xticks(EPOCHS)
        ax.set_xticklabels([str(e) for e in EPOCHS])
        ax.set_xlabel("training epochs")
        ax.set_title(f"corpus {s}", fontsize=9)
        ax.set_ylim(0.6, 1.0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.3)
        print(s, "post", post.round(3), "ens8", ens.round(3), "gap", (post - ens).round(3))
    axes[0].set_ylabel("unseen AUROC (within entropy)")
    h, lab = axes[0].get_legend_handles_labels()
    h += [Patch(color=C["post"], alpha=0.25, lw=0), Patch(color=C["ens"], alpha=0.25, lw=0)]
    lab += ["posterior ahead", "ensemble ahead"]
    fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, bbox_inches="tight")
    fig.savefig(Path(args.out).with_suffix(".png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    main()
